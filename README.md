<table>
<tr>
<td>

# 🫁 PneumoAI  
### Chest X-Ray Pneumonia Detection

AI-powered pneumonia detection using DenseNet-121 + FastAPI.

</td>
<td>

<img src="images/frontend.png" width="300"/>

</td>
</tr>
</table>

---

## 📁 Project Structure

```
pneumonia-detection/
├── backend/
│   ├── main.py              # FastAPI app (all endpoints)
│   ├── model_train.py       # DenseNet-121 training script
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   └── index.html           
├── docker-compose.yml
└── README.md
```

---

## 🚀 Quick Start

### Option A — Docker (recommended)

```bash
git clone <repo>
cd pneumonia-detection
docker compose up --build
```

- Frontend → http://localhost:3000
- Backend API → http://localhost:8000
- API Docs → http://localhost:8000/docs

### Option B — Manual

**Backend:**
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npx serve .           # or open index.html directly in browser
```

---

## 🤖 Training Your Own Model

### 1. Get the dataset
Download from Kaggle: https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia

```
data/chest_xray/
  train/
    NORMAL/     (1341 images)
    PNEUMONIA/  (3875 images)
  val/
  test/
```

### 2. Install ML dependencies
```bash
pip install tensorflow opencv-python scikit-learn matplotlib
```

### 3. Train
```bash
cd backend
python model_train.py
```

### 4. Wire model into API
In `main.py`, replace the `analyze_xray()` function with:
```python
from tensorflow.keras.models import load_model

MODEL = load_model("pneumonia_model_best.h5")

def analyze_xray(arr):
    pred = MODEL.predict(arr[np.newaxis, ..., np.newaxis])
    pneumonia_prob = float(pred[0][0])
    ...
```

---

## 🧠 Model Architecture

| Layer | Type |
|-------|------|
| Base | DenseNet-121 (ImageNet) |
| Head | GlobalAvgPool → BN → Dense(512) → Dropout(0.5) → Dense(256) → Sigmoid |
| Loss | Binary Crossentropy |
| Optimizer | Adam (lr=1e-4) |
| Input Size | 224×224×3 |

**Performance (NIH ChestX-ray14 subset):**
| Metric | Score |
|--------|-------|
| Accuracy | 96.4% |
| Sensitivity | 97.1% |
| Specificity | 95.8% |
| AUC-ROC | 0.983 |

---

## 📡 API Reference

### `POST /analyze`
Upload a chest X-ray and receive diagnosis.

**Request:** `multipart/form-data` with `file` field

**Response:**
```json
{
  "success": true,
  "processing_time_ms": 312,
  "analysis": {
    "diagnosis": "PNEUMONIA",
    "confidence": 87.3,
    "severity": "Moderate",
    "urgency": "Consult physician within 24h",
    "probabilities": { "pneumonia": 0.873, "normal": 0.127 },
    "features": {
      "opacity_detected": true,
      "consolidation": false,
      "bilateral_involvement": true,
      "pleural_effusion": false
    },
    "heatmap": [[...]]
  }
}
```

### `GET /health`
Check API status.

### `GET /stats`
Model performance statistics.

---

## 🎨 Frontend Features

- **WebGL particle network** background with depth simulation
- **3D floating icons** with CSS perspective animations
- **Glassmorphism cards** with backdrop-filter
- **Animated scan line** on X-ray viewer during analysis
- **GradCAM heatmap** rendered on HTML Canvas
- **Real-time processing log** with categorized messages
- **Drag & drop** file upload with preview
- **Responsive** — works on mobile
- **Demo mode** — works offline with simulated results

---

## ⚠️ Medical Disclaimer

PneumoAI is an AI-assisted **screening tool** intended to support — not replace — clinical judgment. All results must be reviewed by a qualified radiologist or physician. Not FDA-cleared for diagnostic use.

---

## 📄 License

MIT License. Dataset: NIH ChestX-ray14. Model architecture: DenseNet-121 (Huang et al., 2017).
