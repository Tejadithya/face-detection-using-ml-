"""
Face detection using OpenCV's DNN module with a pre-trained Caffe SSD model.

Based on: https://www.pyimagesearch.com/2018/02/26/face-detection-with-opencv-and-deep-learning/
"""

import argparse
import sys
from pathlib import Path

import cv2
import imutils
import numpy as np

MODELS_DIR = Path(__file__).parent / "models"
PROTOTXT = MODELS_DIR / "deploy.prototxt"
CAFFEMODEL = MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

CONFIDENCE_THRESHOLD = 0.5
INPUT_SIZE = (300, 300)
MEAN_VALUES = (104.0, 177.0, 123.0)


def load_model() -> cv2.dnn.Net:
    if not PROTOTXT.exists() or not CAFFEMODEL.exists():
        print("[ERROR] Model files not found. Run: python download_models.py")
        sys.exit(1)
    print("[INFO] Loading face detection model...")
    return cv2.dnn.readNetFromCaffe(str(PROTOTXT), str(CAFFEMODEL))


def detect_faces(
    net: cv2.dnn.Net,
    image: np.ndarray,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> tuple[np.ndarray, list[tuple[int, int, int, int, float]]]:
    """Detect faces in an image and draw bounding boxes."""
    (h, w) = image.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, INPUT_SIZE),
        1.0,
        INPUT_SIZE,
        MEAN_VALUES,
    )
    net.setInput(blob)
    detections = net.forward()

    faces = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < confidence_threshold:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (start_x, start_y, end_x, end_y) = box.astype("int")
        faces.append((start_x, start_y, end_x, end_y, confidence))

        text = f"{confidence * 100:.1f}%"
        y = start_y - 10 if start_y - 10 > 10 else start_y + 10
        cv2.rectangle(image, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
        cv2.putText(
            image,
            text,
            (start_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            2,
        )

    return image, faces


def detect_from_image(
    net: cv2.dnn.Net,
    image_path: str,
    output_path: str | None = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    display: bool = True,
) -> list[tuple[int, int, int, int, float]]:
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not read image: {image_path}")
        sys.exit(1)

    image = imutils.resize(image, width=600)
    result, faces = detect_faces(net, image, confidence_threshold)

    print(f"[INFO] Detected {len(faces)} face(s)")
    for i, (x1, y1, x2, y2, conf) in enumerate(faces, 1):
        print(f"  Face {i}: ({x1},{y1})-({x2},{y2}) confidence={conf:.2%}")

    if output_path:
        cv2.imwrite(output_path, result)
        print(f"[INFO] Saved result to {output_path}")

    if display:
        cv2.imshow("Face Detection", result)
        print("[INFO] Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return faces


def detect_from_webcam(
    net: cv2.dnn.Net,
    camera_index: int = 0,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera (index {camera_index})")
        sys.exit(1)

    print("[INFO] Starting webcam. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera")
            break

        frame = imutils.resize(frame, width=600)
        result, faces = detect_faces(net, frame.copy(), confidence_threshold)

        cv2.putText(
            result,
            f"Faces: {len(faces)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Face Detection - Webcam", result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Face detection using OpenCV DNN (SSD + ResNet)"
    )
    parser.add_argument(
        "--image",
        "-i",
        help="Path to input image (omit for webcam mode)",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Path to save output image with detections",
    )
    parser.add_argument(
        "--camera",
        "-c",
        type=int,
        default=0,
        help="Camera index for webcam mode (default: 0)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Minimum detection confidence (default: {CONFIDENCE_THRESHOLD})",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not show result window (useful with --output)",
    )
    args = parser.parse_args()

    net = load_model()

    if args.image:
        detect_from_image(
            net,
            args.image,
            output_path=args.output,
            confidence_threshold=args.confidence,
            display=not args.no_display,
        )
    else:
        detect_from_webcam(net, args.camera, args.confidence)


if __name__ == "__main__":
    main()
