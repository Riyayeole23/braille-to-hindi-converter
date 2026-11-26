
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from braille_detection import detect_braille_dots
from braille_cells import (
    group_rows,
    group_text_lines,
    group_braille_cells,
    find_column_positions,
    find_cell_positions,
    DOT_COLUMN_SPACING,
    COLUMN_TOLERANCE
)


def get_patterns(dots):

    dots = np.asarray(dots, dtype=np.float32)

    rows = group_rows(dots)
    lines = group_text_lines(rows)
    cells = group_braille_cells(dots)

    columns = find_column_positions(dots)
    cell_positions = find_cell_positions(columns)

    # Estimate vertical spacing between Braille dot rows
    row_gaps = []

    for line in lines:
        positions = sorted([
            float(np.mean(row[:, 1]))
            for row in line
        ])

        row_gaps.extend(np.diff(positions))

    if len(row_gaps) == 0:
        print("Could not estimate row spacing.")
        return []

    row_spacing = float(np.median(row_gaps))

    print("\nEstimated dot-row spacing:", row_spacing)

    all_lines = []

    for line_number, line in enumerate(lines):

        observed_rows = sorted([
            float(np.mean(row[:, 1]))
            for row in line
        ])

        if len(observed_rows) == 2:
            expected_rows = [
                observed_rows[0],
                observed_rows[1],
                observed_rows[1] + row_spacing
            ]

        elif len(observed_rows) == 3:
            expected_rows = observed_rows

        else:
            print("Skipping line", line_number + 1)
            continue

        line_min = observed_rows[0] - 8
        line_max = observed_rows[-1] + 8

        line_cells = []

        for cell in cells:
            if (
                np.min(cell[:, 1]) >= line_min
                and np.max(cell[:, 1]) <= line_max
            ):
                line_cells.append(cell)

        # Sort cells from left to right
        line_cells.sort(
            key=lambda cell: np.mean(cell[:, 0])
        )

        line_patterns = []

        for cell in line_cells:

            pattern = ["0"] * 6

            # Find the estimated starting column of this cell
            left_x = min(
                cell_positions,
                key=lambda pos: min(
                    np.min(np.abs(cell[:, 0] - pos)),
                    np.min(
                        np.abs(
                            cell[:, 0] -
                            (pos + DOT_COLUMN_SPACING)
                        )
                    )
                )
            )

            for x, y in cell:

                row_index = min(
                    range(3),
                    key=lambda i: abs(y - expected_rows[i])
                )

                if abs(y - expected_rows[row_index]) > 8:
                    continue

                if abs(x - left_x) <= COLUMN_TOLERANCE:
                    position = row_index

                elif abs(
                    x - (left_x + DOT_COLUMN_SPACING)
                ) <= COLUMN_TOLERANCE:
                    position = row_index + 3

                else:
                    continue

                pattern[position] = "1"

            line_patterns.append("".join(pattern))

        all_lines.append(line_patterns)

    return all_lines


def main():

    project_folder = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    image_path = os.path.join(
        project_folder,
        "test_images",
        "sample.png"
    )

    print("BRAILLE PATTERN EXTRACTION")
    print("==========================")

    if not os.path.exists(image_path):
        print("Sample image not found!")
        return

    dots = detect_braille_dots(image_path)

    if dots is None or len(dots) == 0:
        print("No dots detected.")
        return

    all_lines = get_patterns(dots)

    print("\n========== FINAL PATTERNS ==========")

    for i, line in enumerate(all_lines):

        print("\nTEXT LINE", i + 1)

        for j, pattern in enumerate(line):
            print("Cell", j + 1, ":", pattern)

        print("Total cells:", len(line))

    print("\nTotal extracted cells:",
          sum(len(line) for line in all_lines))


if __name__ == "__main__":
    main()
