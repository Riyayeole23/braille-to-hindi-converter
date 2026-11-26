
import cv2
import numpy as np


def correct_tilt(points):
    """
    Correct slight image rotation using PCA.
    """

    points = np.asarray(points, dtype=np.float32)

    if len(points) < 3:
        return points, 0.0

    center = np.mean(points, axis=0)
    centered = points - center

    covariance = np.cov(centered.T)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    direction = eigenvectors[:, np.argmax(eigenvalues)]

    angle = np.degrees(
        np.arctan2(direction[1], direction[0])
    )

    if angle > 45:
        angle -= 90
    elif angle < -45:
        angle += 90

    corrected_angle = -angle

    radians = np.radians(corrected_angle)

    rotation = np.array([
        [np.cos(radians), -np.sin(radians)],
        [np.sin(radians), np.cos(radians)]
    ])

    corrected = (points - center) @ rotation.T + center

    return corrected, corrected_angle


def estimate_spacing(points):
    """
    Estimate distance between nearby detected dots.
    """

    if len(points) < 2:
        return None

    distances = np.linalg.norm(
        points[:, None, :] - points[None, :, :],
        axis=2
    )

    np.fill_diagonal(distances, np.inf)

    nearest = np.min(distances, axis=1)

    return float(np.median(nearest))


def group_braille_cells(points):
    """
    Create experimental groups of nearby Braille dots.

    Note: This is a preliminary grouping method.
    It does not yet guarantee correct Braille cells.
    """

    points = np.asarray(points, dtype=np.float32)

    if len(points) < 2:
        print("Not enough dots to group.")
        return []

    # Step 1: Correct slight tilt
    points, angle = correct_tilt(points)

    print("Estimated correction angle:", round(angle, 2))

    # Step 2: Sort dots from top to bottom
    points = points[np.argsort(points[:, 1])]

    # Step 3: Estimate dot spacing
    spacing = estimate_spacing(points)

    if spacing is None or spacing <= 0:
        print("Unable to estimate dot spacing.")
        return []

    print("Estimated dot spacing:", round(spacing, 2))

    # Step 4: Group nearby points
    cells = []

    # Store integer indexes instead of NumPy arrays
    remaining = list(range(len(points)))

    while remaining:

        first_index = remaining.pop(0)

        first = points[first_index]

        cell = [first]

        selected_indices = []

        for index in remaining:

            point = points[index]

            dx = abs(point[0] - first[0])
            dy = abs(point[1] - first[1])

            if (
                dx <= spacing * 2.5
                and dy <= spacing * 3.5
            ):
                cell.append(point)
                selected_indices.append(index)

        # Remove selected indexes safely
        remaining = [
            index
            for index in remaining
            if index not in selected_indices
        ]

        cells.append(np.array(cell))

    print("Candidate groups:", len(cells))

    return cells


def show_cells(image, cells):
    """
    Display candidate groups with different numbers.
    """

    output = image.copy()

    for cell_number, cell in enumerate(cells):

        for x, y in cell:

            cv2.circle(
                output,
                (int(x), int(y)),
                7,
                (0, 255, 0),
                2
            )

        if len(cell) > 0:

            x, y = cell[0]

            cv2.putText(
                output,
                str(cell_number + 1),
                (int(x), int(y) - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                2
            )

    cv2.imshow("Braille Candidate Groups", output)

    print("Press any key to close the grouping window.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
