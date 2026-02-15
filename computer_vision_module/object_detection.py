import cv2
import numpy as np
import argparse
import os


def detect_objects(frame, min_area=1500):
    """
    Detect rectangular warehouse-like objects using edge detection and contour analysis.
    """

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)

    # Dilate edges to close gaps
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    object_count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Filter small noise
        if area > min_area:
            x, y, w, h = cv2.boundingRect(cnt)

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Calculate center
            center_x = x + w // 2
            center_y = y + h // 2

            # Draw center
            cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)

            # Display dimensions
            label = f"W:{w}px H:{h}px"
            center_label = f"({center_x},{center_y})"

            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            cv2.putText(frame, center_label, (x, y + h + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            print(f"\nObject {object_count + 1}")
            print(f"Width: {w}px, Height: {h}px")
            print(f"Center: ({center_x}, {center_y})")

            object_count += 1

    cv2.putText(frame, f"Objects Detected: {object_count}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    return frame


def process_image(image_path, output_path=None):
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Could not read image.")
        return

    result = detect_objects(image)

    cv2.imshow("Detected Objects", result)

    if output_path:
        cv2.imwrite(output_path, result)
        print(f"Output saved at {output_path}")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = detect_objects(frame)

        cv2.imshow("Video Detection", result)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--video", type=str, help="Path to input video")
    parser.add_argument("--output", type=str, help="Path to save output image")

    args = parser.parse_args()

    if args.image:
        process_image(args.image, args.output)

    elif args.video:
        process_video(args.video)

    else:
        print("Please provide --image or --video argument.")
