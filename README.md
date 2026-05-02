# Surface Defect Detection — YOLOv8

End-to-end computer vision project for detecting surface defects on manufacturing lines using YOLOv8, deployed via FastAPI, Docker, and HuggingFace Spaces.

## Project Overview

Detects 6 types of surface defects from the NEU Surface Defect Dataset:

| Class | mAP50 |
|---|---|
| patches | 0.919 |
| inclusion | 0.831 |
| pitted_surface | 0.815 |
| scratches | 0.804 |
| crazing | 0.511 |
| rolled-in_scale | 0.504 |

**Overall mAP50: 0.731 — mAP50-95: 0.389**

---

## Project Structure

```
├── object-detection-neu.ipynb   # full training pipeline
├── defect_api/                  # deployment code
│   ├── app/
│   │   ├── main.py              # FastAPI app
│   │   └── model.py             # inference logic
│   ├── app.py                   # HuggingFace Gradio interface
│   ├── Dockerfile
│   └── requirements.txt
├── Classes Distribution Among Dataset.png
├── Samples of our Dataset.png
└── Samples of our Dataset with BOXES.png
```

---

## Dataset

- **Source:** NEU Surface Defect Database
- **Classes:** 6 defect types
- **Split:** 80% train / 10% val / 10% test
- **Annotation:** Roboflow (YOLO format bounding boxes)

---

## Model

- **Architecture:** YOLOv8s
- **Training:** Transfer learning from ImageNet pretrained weights
- **Key settings:**
  - Image size: 640×640
  - Epochs: 50 (unfrozen backbone)
  - Optimizer: SGD, lr=0.001
  - Augmentation: mosaic, flips, HSV shifts

---

## Training Results

| Run | mAP50 | mAP50-95 | Notes |
|---|---|---|---|
| Run 1 | 0.713 | 0.350 | baseline, frozen backbone |
| Run 2 | 0.700 | 0.356 | lower LR, more regularization |
| Run 3 | **0.731** | **0.389** | unfrozen backbone — best |
| Run 4 | 0.729 | 0.370 | continued from Run 3 |

---

## Deployment

### Local — FastAPI

```bash
cd defect_api
pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Test:
```python
import requests

with open("image.jpg", "rb") as f:
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        files={"file": ("image.jpg", f, "image/jpeg")}
    )
print(response.json())
```

### Docker

```bash
docker build -t defect-api .
docker run -p 8000:8000 defect-api
```

### HuggingFace Spaces

Live demo: [https://huggingface.co/spaces/Elsaraf/defect-detection](https://huggingface.co/spaces/Elsaraf/defect-detection)

---

## API Response Format

```json
{
  "num_defects": 2,
  "needs_human_review": true,
  "inference_ms": 45.2,
  "detections": [
    {
      "class_name": "patches",
      "confidence": 0.871,
      "bbox": [120.5, 80.2, 340.1, 210.4],
      "human_review": false
    },
    {
      "class_name": "crazing",
      "confidence": 0.431,
      "bbox": [50.0, 30.1, 180.3, 95.2],
      "human_review": true
    }
  ]
}
```

---

## Skills Learned

- YOLOv8 training and fine-tuning
- Transfer learning and backbone freezing
- Dataset preparation and annotation with Roboflow
- Model evaluation (mAP, precision, recall, confusion matrix)
- FastAPI inference endpoint
- Docker containerization
- HuggingFace Spaces deployment

---

## Author

**Elsaraf** — [github.com/Elsaraf1](https://github.com/Elsaraf1)
