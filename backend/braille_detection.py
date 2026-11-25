
import cv2
import numpy as np
import os


def detect_braille_dots(image_path):

    if not os.path.exists(image_path):
        print("Image not found!")
        return

    image = cv2.imread(image_path)

    if image is None:
        print("Unable to read image!")
        return

    # 1. Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Background correction
    background = cv2.GaussianBlur(gray, (51, 51), 0)
    corrected = cv2.divide(gray, background, scale=255)

    # 3. Contrast enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    enhanced = clahe.apply(corrected)

    # 4. Noise reduction
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # 5. Adaptive thresholding
    threshold = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        4
    )

    # 6. Find connected components
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            threshold,
            connectivity=8
        )
    )

    output = image.copy()
    detected_count = 0

    # 7. Draw candidate regions
    for i in range(1, count):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        if area < 3 or area > 2000:
            continue

        if w < 2 or h < 2:
            continue

        center_x, center_y = centroids[i]

        cv2.circle(
            output,
            (int(center_x), int(center_y)),
            4,
            (0, 255, 0),
            2
        )

        detected_count += 1

    print("Total components:", count - 1)
    print("Candidate regions:", detected_count)

    # 8. Display results
    cv2.imshow("Original Image", image)
    cv2.imshow("Enhanced Image", enhanced)
    cv2.imshow("Threshold Image", threshold)
    cv2.imshow("Candidate Dots", output)

    print("Press any key on an image window to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


image_path = input("Enter image path: ")
detect_braille_dots(image_path)

