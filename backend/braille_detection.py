import cv2
import numpy as np
import os

# ================= SETTINGS =================
WORK_WIDTH = 900     # image is resized to this width
DOT_RADIUS = None    # None = auto-detect dot size. Or set a number (px) to force it
MIN_REL_STRENGTH = 0.40    # keep a dot only if it is >= this fraction of a typical dot's strength
                           #   raise (0.5-0.6) -> fewer false dots | lower (0.25-0.3) -> catch faint dots
USE_GRID_FILTER = True    # real dots lie in rows/columns; lone points are removed
MIN_ROW_SUPPORT = 3       # a dot must share its row with at least this many dots
MIN_COL_SUPPORT = 2       # ...and its column with at least this many dots
SHOW_WINDOWS = True
SAVE_RESULT = True    # saves <image>_dots.png next to the input
# ============================================


def shift(img, tx, ty):
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def local_peaks(resp, thr, window):
    k = max(3, int(window) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = (resp == cv2.dilate(resp, kernel)) & (resp > thr)
    ys, xs = np.where(mask)
    return np.column_stack([xs, ys]).astype(np.float32), resp[ys, xs]


def crop_to_content(image):
    """Remove black/empty borders (e.g. screenshots) so they don't ruin the lighting correction."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = gray > 40
    rows = np.where(mask.mean(axis=1) > 0.5)[0]
    if len(rows) < 20:
        return image
    cols = np.where(mask[rows[0]:rows[-1] + 1].mean(axis=0) > 0.5)[0]
    if len(cols) < 20:
        return image
    pad = 4   # stay slightly inside the edge
    y0, y1 = rows[0] + pad, rows[-1] - pad
    x0, x1 = cols[0] + pad, cols[-1] - pad
    return image[y0:y1, x0:x1]


def flatten_lighting(image):
    """Float image where the flat paper is ~0 and dots are +/- bumps (no clipping)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    background = cv2.GaussianBlur(gray, (0, 0), image.shape[1] / 25.0)
    flat = gray / (background + 1e-3) - 1.0
    return np.clip(flat, -0.5, 0.5)


def dog_halves(flat, sigma):
    g1 = cv2.GaussianBlur(flat, (0, 0), sigma)
    g2 = cv2.GaussianBlur(flat, (0, 0), sigma * 1.6)
    D = g2 - g1
    dark = np.clip(D, 0, None)       # shadow side
    bright = np.clip(-D, 0, None)    # highlight side
    dark /= (dark.std() + 1e-9)
    bright /= (bright.std() + 1e-9)
    return dark, bright


def estimate_dot_radius(flat):
    """Pick the blur scale where bump responses are strongest."""
    best_s, best_score = 3.0, -1
    for s in np.arange(2.0, 14.1, 1.0):
        D = np.abs(cv2.GaussianBlur(flat, (0, 0), s * 1.6) -
                   cv2.GaussianBlur(flat, (0, 0), s))
        n = max(50, int(0.002 * D.size))
        score = np.partition(D.ravel(), -n)[-n:].mean()
        if score > best_score:
            best_s, best_score = s, score
    return best_s * 1.414


def find_light_offset(dark, bright, r):
    """Try many light directions; the correct one makes shadow+highlight line up."""
    best_v, best_score = np.array([0.0, 0.0]), -1
    for mag in (0.4 * r, 0.7 * r, 1.0 * r, 1.3 * r):
        for ang in np.deg2rad(np.arange(0, 360, 15)):
            v = np.array([mag * np.cos(ang), mag * np.sin(ang)])
            cm = np.sqrt(shift(dark, v[0] / 2, v[1] / 2) *
                         shift(bright, -v[0] / 2, -v[1] / 2))
            n = max(30, int(0.0005 * cm.size))
            score = np.partition(cm.ravel(), -n)[-n:].mean()
            if score > best_score:
                best_v, best_score = v, score
    return best_v


def cluster_1d(vals, tol):
    order = np.argsort(vals)
    labels = np.empty(len(vals), dtype=int)
    lab = 0
    labels[order[0]] = 0
    for a, b in zip(order[:-1], order[1:]):
        if vals[b] - vals[a] > tol:
            lab += 1
        labels[b] = lab
    return labels


def grid_filter(pts, r):
    if len(pts) < 4:
        return np.ones(len(pts), dtype=bool)
    tol = 0.6 * r
    rows = cluster_1d(pts[:, 1], tol)
    cols = cluster_1d(pts[:, 0], tol)
    row_n = np.bincount(rows)[rows]
    col_n = np.bincount(cols)[cols]
    return (row_n >= MIN_ROW_SUPPORT) & (col_n >= MIN_COL_SUPPORT)


def detect_braille_dots(image_path):
    if not os.path.exists(image_path):
        print("Image not found!")
        return
    image = cv2.imread(image_path)
    if image is None:
        print("Unable to read image!")
        return

    image = crop_to_content(image)
    scale = WORK_WIDTH / image.shape[1]
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # 1. Lighting correction (float, no clipping so bright highlights survive)
    flat = flatten_lighting(image)
    flat = cv2.GaussianBlur(flat, (0, 0), 0.8)          # tiny denoise

    # 2. Dot size
    r = float(DOT_RADIUS) if DOT_RADIUS else estimate_dot_radius(flat)
    print("Dot radius used (px):", round(r, 1))

    # 3. Shadow / highlight halves, and the lighting direction
    dark, bright = dog_halves(flat, r / 1.414)
    v = find_light_offset(dark, bright, r)
    print("Highlight/shadow offset (px):", np.round(v, 1))

    # 4. Centre map = GEOMETRIC MEAN of the two halves.
    #    A real dot needs BOTH its shadow and its highlight, so false centres
    #    between neighbouring dots or on paper texture/watermark disappear.
    center_map = np.sqrt(shift(dark, v[0] / 2, v[1] / 2) *
                         shift(bright, -v[0] / 2, -v[1] / 2))
    center_map = cv2.GaussianBlur(center_map, (0, 0), max(1.0, r * 0.2))

    # 5. Peaks + threshold relative to typical dot strength
    floor = np.median(center_map) + 3 * center_map.std()
    pts, vals = local_peaks(center_map, floor, r * 1.5)
    if len(pts) < 2:
        print("Too few dots found.")
        return
    ref = np.percentile(vals, 75)
    keep = vals >= MIN_REL_STRENGTH * ref
    pts, vals = pts[keep], vals[keep]
    print("Peaks after strength filter:", len(pts))

    # 6. Grid check (real dots sit in rows and columns)
    if USE_GRID_FILTER and len(pts) >= 4:
        g = grid_filter(pts, r)
        pts = pts[g]

    final = pts
    print("Braille dots detected:", len(final))

    # 7. Draw
    output = image.copy()
    for x, y in final:
        c = (int(round(x)), int(round(y)))
        cv2.circle(output, c, max(3, int(r)), (0, 255, 0), 2)
        cv2.circle(output, c, 1, (0, 0, 255), -1)

    if SAVE_RESULT:
        out_path = os.path.splitext(image_path)[0] + "_dots.png"
        cv2.imwrite(out_path, output)
        print("Saved:", out_path)

    if SHOW_WINDOWS:
        resp_vis = cv2.normalize(center_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        try:
            for name, img in [("Original", image),
                              ("Dot Response", resp_vis),
                              ("Braille Dots", output)]:
                cv2.namedWindow(name, cv2.WINDOW_NORMAL)
                cv2.imshow(name, img)
            print("Press any key on an image window to close.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("(No display available - see the saved image.)")
    return final


if __name__ == "__main__":
    path = input("Enter image path: ").strip().strip('"')
    detect_braille_dots(path)
