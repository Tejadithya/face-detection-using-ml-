"""Download pre-trained Caffe face detection model files."""

import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).parent / "models"

FILES = {
    "deploy.prototxt": (
        "https://raw.githubusercontent.com/opencv/opencv/master/"
        "samples/dnn/face_detector/deploy.prototxt"
    ),
    "res10_300x300_ssd_iter_140000.caffemodel": (
        "https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
        "dnn_samples_face_detector_20170830/"
        "res10_300x300_ssd_iter_140000.caffemodel"
    ),
}


def download_models() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    for filename, url in FILES.items():
        dest = MODELS_DIR / filename
        if dest.exists():
            print(f"[SKIP] {filename} already exists")
            continue
        print(f"[DOWNLOAD] {filename} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"[OK] Saved to {dest}")


if __name__ == "__main__":
    download_models()
