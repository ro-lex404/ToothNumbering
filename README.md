# Tooth Numbering

An object-detection project that identifies permanent teeth in dental images and reports their FDI tooth numbers.

The repository includes a trained YOLOv11 model, a prepared 497-image dataset, training notebooks and scripts, and example prediction outputs. The model distinguishes all 32 permanent FDI positions.

<p align="center">
  <img src="test-images-and-outputs/output-test-image-1.png" alt="Example tooth detection output" width="48%">
  <img src="test-images-and-outputs/output-test-image-2.png" alt="Example tooth detection output" width="48%">
</p>

## Features

- Detects 32 permanent tooth positions using FDI World Dental Federation numbering
- Provides bounding boxes and confidence scores for detected teeth
- Includes a ready-to-use trained model in `best.pt`
- Includes train, validation, and test datasets in YOLO format
- Provides a Kaggle training notebook and a local inference example

## Model Performance

The included model was trained with YOLO11s for 60 epochs.

| Metric | Validation result |
|---|---:|
| Precision | 0.841 |
| Recall | 0.871 |
| mAP50 | 0.889 |
| mAP50-95 | 0.599 |

These values are the final validation metrics recorded in `tooth-labelling.ipynb`. They should be validated on additional clinical data before use in production or a clinical workflow.

## Dataset

The prepared dataset contains 497 labeled images:

| Split | Images |
|---|---:|
| Training | 347 |
| Validation | 100 |
| Test | 50 |

The repository uses the standard YOLO directory layout:

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Each label file contains YOLO-format bounding-box annotations. Class IDs are mapped to FDI tooth numbers in `data.yaml`.

## FDI Tooth Classes

| Quadrant | Tooth types and FDI numbers |
|---|---|
| Upper right | 11, 12, 13, 14, 15, 16, 17, 18 |
| Upper left | 21, 22, 23, 24, 25, 26, 27, 28 |
| Lower left | 31, 32, 33, 34, 35, 36, 37, 38 |
| Lower right | 41, 42, 43, 44, 45, 46, 47, 48 |

The exact YOLO class-ID to FDI-number mapping is available in `data.yaml`.

## Requirements

- Python 3.10 or newer
- NVIDIA GPU and CUDA are recommended for training, but CPU inference is supported
- Ultralytics
- OpenCV
- Matplotlib
- PyTorch

Install the inference dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install ultralytics opencv-python matplotlib
```

## Run Inference

Place an image at the repository root and run:

```bash
python test-model-script.py
```

The example script currently expects `test-image-1.jpg`, loads `best.pt`, applies confidence and IoU thresholds, prints detected class IDs and confidence scores, and displays the annotated image.

To infer on a different image, update this line in `test-model-script.py`:

```python
source="test-image-1.jpg"
```

For example:

```python
source="test-images-and-outputs/output-test-image-1.png"
```

You can also run inference directly in Python:

```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model.predict(
    source="path/to/image.jpg",
    conf=0.2,
    iou=0.3,
)

for result in results:
    result.show()
```

Each detected box exposes:

- `r.boxes.cls`: class ID
- `r.boxes.conf`: confidence score
- `r.boxes.xyxy`: bounding-box coordinates

## Train the Model

Open `tooth-labelling.ipynb` in Kaggle or Jupyter. The notebook installs Ultralytics and trains YOLO11s on the dataset for 60 epochs.

Before training outside Kaggle, update `path` in `data.yaml` to the root of the local dataset:

```yaml
path: /absolute/path/to/your/dataset
train: train/images
val: val/images
test: test/images
```

Then train with Ultralytics:

```bash
yolo detect train model=yolo11s.pt data=data.yaml epochs=60 imgsz=640
```

## Prepare the Dataset

`reorganize-script.py` shows the original dataset preparation workflow. It expects a source directory with this layout:

```text
ToothNumber_TaskDataset/
├── images/
└── labels/
```

Run it to create a 70/20/10 train/validation/test split:

```bash
python reorganize-script.py
```

The script copies files into `dataset/` and uses random shuffling. Set a fixed NumPy or Python random seed before running reproducible dataset splits.

## Repository Files

| File or directory | Purpose |
|---|---|
| `best.pt` | Trained YOLO11 weights |
| `data.yaml` | Dataset paths and FDI class mapping |
| `tooth-labelling.ipynb` | Kaggle training and validation notebook |
| `test-model-script.py` | Example local inference script |
| `reorganize-script.py` | Dataset split preparation script |
| `dataset/` | Prepared train, validation, and test data |
| `test-images-and-outputs/` | Example input/output images |
| `approach-used.pdf` | Project approach report |

## Medical-Use Disclaimer

This repository is for research and educational use. It is not a certified medical device and should not be used alone to make clinical decisions, assign patient treatments, or replace review by a qualified dental professional.
