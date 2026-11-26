
import cv2
import os
import sys

# Make sure Python can import files from the backend folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from braille_detection import detect_braille_dots
from braille_cells import group_braille_cells, show_cells


def main():

    print("========== BRAILLE GROUPING TEST ==========")

    # Image path
    image_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "test_images",
        "sample.png"
    )

    print("\nStep 1: Checking image...")

    if not os.path.exists(image_path):
        print("ERROR: sample.png not found!")
        return

    image = cv2.imread(image_path)

    if image is None:
        print("ERROR: Unable to read image!")
        return

    print("Image loaded successfully.")

    # Match image size with detection coordinates
    work_width = 1200
    scale = work_width / image.shape[1]

    display_image = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    print("\nStep 2: Detecting Braille dots...")

    dots = detect_braille_dots(image_path)

    if dots is None or len(dots) == 0:
        print("ERROR: No dots detected!")
        return

    print("\nTotal detected dots:", len(dots))
    print("Dot coordinates:")
    print(dots)

    print("\nStep 3: Grouping dots into candidate cells...")

    cells = group_braille_cells(dots)

    if len(cells) == 0:
        print("No candidate groups created.")
        return

    print("\nStep 4: Grouping completed.")

    for i, cell in enumerate(cells):
        print("Group", i + 1, "contains", len(cell), "dots")

    print("\nStep 5: Displaying candidate groups...")

    show_cells(display_image, cells)

    print("\n========== TEST COMPLETED ==========")


if __name__ == "__main__":
    main()
