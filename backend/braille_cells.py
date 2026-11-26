
import cv2
import numpy as np
import os

# =============== SETTINGS ===============
ROW_TOLERANCE = 8
COLUMN_TOLERANCE = 12

MIN_CELL_GAP = 65
MAX_CELL_GAP = 90

DOT_COLUMN_SPACING = 26
WORK_WIDTH = 900

SAVE_RESULT = True
SHOW_WINDOWS = True
# ========================================


def cluster_positions(values, tolerance):
    """Group nearby coordinates together."""

    if len(values) == 0:
        return []

    sorted_values = np.sort(values)
    groups = [[sorted_values[0]]]

    for value in sorted_values[1:]:
        if value - groups[-1][-1] <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])

    return [np.mean(group) for group in groups]


def group_rows(dots):
    """Group dots into horizontal rows."""

    row_positions = cluster_positions(
        dots[:, 1],
        ROW_TOLERANCE
    )

    rows = []

    for y in row_positions:
        row_dots = dots[
            np.abs(dots[:, 1] - y) <= ROW_TOLERANCE
        ]

        rows.append(row_dots)

    return rows


def group_text_lines(rows):
    """Group nearby dot rows into text lines."""

    if len(rows) == 0:
        return []

    row_positions = [
        np.mean(row[:, 1])
        for row in rows
    ]

    gaps = np.diff(row_positions)

    if len(gaps) == 0:
        return [rows]

    small_gaps = gaps[
        (gaps >= 15) & (gaps <= 50)
    ]

    normal_gap = (
        np.median(small_gaps)
        if len(small_gaps) > 0
        else 26
    )

    split_limit = normal_gap * 1.8

    text_lines = []
    current_line = [rows[0]]

    for i in range(1, len(rows)):

        gap = row_positions[i] - row_positions[i - 1]

        if gap > split_limit:
            text_lines.append(current_line)
            current_line = []

        current_line.append(rows[i])

    text_lines.append(current_line)

    return text_lines


def find_column_positions(dots):
    """Find the horizontal positions of detected dot columns."""

    return cluster_positions(
        dots[:, 0],
        COLUMN_TOLERANCE
    )


def estimate_cell_spacing(columns):
    """Estimate the repeated horizontal distance between cells."""

    gaps = np.diff(columns)

    possible_gaps = gaps[
        (gaps >= MIN_CELL_GAP) &
        (gaps <= MAX_CELL_GAP)
    ]

    if len(possible_gaps) == 0:
        return 78

    return float(np.median(possible_gaps))


def find_cell_positions(columns):
    """
    Estimate cell starting positions.

    A cell can still be included if only one
    of its two columns contains detected dots.
    """

    if len(columns) == 0:
        return []

    spacing = estimate_cell_spacing(columns)

    first_position = columns[0]
    last_position = columns[-1]

    cell_positions = []

    position = first_position

    while position <= last_position:

        cell_positions.append(position)
        position += spacing

    return cell_positions


def group_braille_cells(dots):
    """Group detected dots into candidate Braille cells."""

    if dots is None or len(dots) == 0:
        return []

    dots = np.asarray(dots, dtype=np.float32)

    rows = group_rows(dots)

    text_lines = group_text_lines(rows)

    columns = find_column_positions(dots)

    cell_positions = find_cell_positions(columns)

    cells = []

    for line_number, line in enumerate(text_lines):

        line_dots = np.vstack(line)

        for cell_x in cell_positions:

            left_column = (
                np.abs(line_dots[:, 0] - cell_x)
                <= COLUMN_TOLERANCE
            )

            right_column = (
                np.abs(
                    line_dots[:, 0] -
                    (cell_x + DOT_COLUMN_SPACING)
                )
                <= COLUMN_TOLERANCE
            )

            selected = line_dots[
                left_column | right_column
            ]

            if len(selected) > 0:
                cells.append(selected)

    return cells


def show_cells(image, cells):
    """Display candidate Braille cells with blue boxes."""

    output = image.copy()

    scale = image.shape[1] / WORK_WIDTH

    for i, cell in enumerate(cells):

        scaled = cell * scale

        x_min = int(np.min(scaled[:, 0]))
        x_max = int(np.max(scaled[:, 0]))

        y_min = int(np.min(scaled[:, 1]))
        y_max = int(np.max(scaled[:, 1]))

        cv2.rectangle(
            output,
            (x_min - 12, y_min - 12),
            (x_max + 12, y_max + 12),
            (255, 0, 0),
            2
        )

        for x, y in scaled:
            cv2.circle(
                output,
                (int(x), int(y)),
                5,
                (0, 255, 0),
                2
            )

        cv2.putText(
            output,
            str(i + 1),
            (x_min, max(20, y_min - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    if SAVE_RESULT:

        output_path = os.path.join(
            os.path.dirname(
                os.path.dirname(
                    os.path.abspath(__file__)
                )
            ),
            "test_images",
            "braille_cells_result.png"
        )

        cv2.imwrite(output_path, output)

        print("\nSaved result:", output_path)

    if SHOW_WINDOWS:

        try:
            cv2.namedWindow(
                "Braille Cell Groups",
                cv2.WINDOW_NORMAL
            )

            cv2.imshow(
                "Braille Cell Groups",
                output
            )

            print("Press any key to close the window.")

            cv2.waitKey(0)
            cv2.destroyAllWindows()

        except cv2.error:
            print("Could not display image.")

    return output
