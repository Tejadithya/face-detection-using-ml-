# Face Detection using Machine Learning

Real-time and image-based face detection using OpenCV's Deep Neural Network (DNN) module with a pre-trained **SSD (Single Shot Detector)** model backed by a **ResNet** base network.

## How It Works

1. **Model**: Uses OpenCV's Caffe-based face detector (`res10_300x300_ssd_iter_140000`)
2. **Pipeline**: Image → resize to 300×300 → blob normalization → DNN forward pass → bounding boxes
3. **Output**: Draws green rectangles around detected faces with confidence scores

## Project Structure

```
face-detection-using-ml-/
├── face_detection.py      # Main CLI script (webcam + image)
├── face_detection.ipynb   # Jupyter notebook tutorial
├── download_models.py     # Download pre-trained model weights
├── requirements.txt       # Python dependencies
├── setup.bat / setup.sh   # One-command setup scripts
├── sample.jpg             # Sample image for testing
├── models/                # Pre-trained Caffe model files
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
└── README.md
```

## Setup

### Quick setup (recommended)

**Windows:**
```bash
setup.bat
```

**macOS/Linux:**
```bash
chmod +x setup.sh && ./setup.sh
```

### Manual setup

#### 1. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download model files

Model files are included in `models/`. If missing, run:

```bash
python download_models.py
```

## Usage

### Webcam (real-time detection)

```bash
python face_detection.py
```

Press **q** to quit.

### Detect faces in an image

```bash
python face_detection.py --image path/to/photo.jpg
```

### Save output image

```bash
python face_detection.py --image photo.jpg --output result.jpg
```

### Adjust confidence threshold

```bash
python face_detection.py --confidence 0.7
```

### Use a different camera

```bash
python face_detection.py --camera 1
```

## Jupyter Notebook

Open `face_detection.ipynb` for a step-by-step walkthrough of the detection pipeline. The notebook works locally (no Google Colab required).

```bash
jupyter notebook face_detection.ipynb
```

## CLI Options

| Flag | Description |
|------|-------------|
| `--image`, `-i` | Input image path (webcam mode if omitted) |
| `--output`, `-o` | Save annotated image to this path |
| `--camera`, `-c` | Camera index (default: 0) |
| `--confidence` | Min detection confidence 0–1 (default: 0.5) |
| `--no-display` | Skip showing the result window |

## Requirements

- Python 3.8+
- Webcam (for live detection)
- See `requirements.txt` for package versions

## Reference

- [Face detection with OpenCV and deep learning](https://www.pyimagesearch.com/2018/02/26/face-detection-with-opencv-and-deep-learning/) — PyImageSearch
- [OpenCV DNN face detector](https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector)

## License

This project uses OpenCV's pre-trained models. See the [OpenCV license](https://opencv.org/license/) for model usage terms.
