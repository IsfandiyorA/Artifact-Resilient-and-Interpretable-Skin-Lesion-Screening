# SkinLesionAI — Artifact-Resilient and Interpretable Skin Lesion Screening

**Author:** Aminjonov Isfandiyor (Student ID: `230257`)  
**Institution:** Central Asian University (CAU) — School of Engineering, BSc in Computer Science  
**Courses:** Computer Vision (`4-COV-10-413`) & Scientific Research and Communication (`SRC`), Fall 2026

An end-to-end, locally hosted dermoscopic skin lesion screening pipeline combining automated image quality assessment, dark-vignette cropping, resolution-adaptive DullRazor hair removal, a compound-scaled **EfficientNet-B0** classifier trained with per-class **Focal Loss**, **4× Test-Time Augmentation (TTA)**, **Temperature Scaling** calibration, and **LayerCAM / EigenCAM** visual explainability inside a **FastAPI** web dashboard.

---

## 1. Repository Structure

```text
SkinLesionAI/
├── web_app.py                  # FastAPI + Uvicorn local inference server (localhost:8000)
├── web/                        # Custom HTML/CSS/JS clinical screening interface
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── config.js
├── src/
│   ├── preprocessing.py        # Quality check, dark-vignette crop, adaptive DullRazor, Shades of Gray (optional)
│   ├── dataset.py              # HAM10000Dataset (with disk cache) & leakage-free StratifiedGroupKFold
│   ├── model.py                # EfficientNet-B0, per-class FocalLoss, 4x TTA, Temperature Scaling calibration
│   ├── train.py                # Reproducible AMP training CLI + automatic validation calibration
│   ├── evaluate.py             # Internal HAM10000 test evaluation CLI (ROC-AUC, PR-AUC, Sensitivity/Specificity)
│   ├── evaluate_ph2.py         # Zero-shot external validation on Portuguese PH² dataset
│   ├── explain.py              # Offline Grad-CAM++ heatmap export script
│   └── utils.py                # Preprocessing re-exports
├── tests/
│   └── test_pipeline.py        # 11 automated unit tests (loss, preprocessing, calibration, zero split leakage)
├── models/                     # Trained weights & calibration (gitignored)
│   ├── best_efficientnet_dullrazor.pth
│   └── calibration.json
├── data/                       # Local datasets & cache (gitignored)
│   ├── HAM10000_metadata.csv
│   ├── images/
│   └── ph2/
│       ├── PH2_dataset.txt
│       └── images/
└── requirements.txt
```

---

## 2. Setup & Installation

**Tested Environment:** Python `3.12`, PyTorch `2.6.0+cu124`, NVIDIA GeForce RTX 3050 Laptop GPU (`6 GB VRAM`), Windows 11.

```powershell
# 1. Clone the repository
git clone https://github.com/IsfandiyorA/Artifact-Resilient-and-Interpretable-Skin-Lesion-Screening.git
cd Artifact-Resilient-and-Interpretable-Skin-Lesion-Screening

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

*(For NVIDIA CUDA support, install PyTorch matching your CUDA toolkit from https://pytorch.org/get-started/locally/.)*

---

## 3. Data Sources & Expected Layout

1. **HAM10000 (Internal Training, Validation & Test — 10,015 images)**  
   - Source: P. Tschandl et al., *Scientific Data* (2018), ISIC Archive (`https://doi.org/10.1038/sdata.2018.161`).  
   - Place `HAM10000_metadata.csv` in `data/` and all `.jpg` lesion images in `data/images/`.  
   - Binary target mapping: **Malignant (`1`)** = `mel`, `bcc` (`16.2%`); **Benign (`0`)** = `nv`, `bkl`, `df`, `vasc`, `akiec` (`83.8%`).  
   - Splitting: `StratifiedGroupKFold` grouped strictly by `lesion_id` (`seed=42`) → **7,153 train / 1,431 val / 1,431 test** (`0%` patient/lesion overlap).

2. **PH² Dataset (Zero-Shot External Validation — 200 images + expert binary lesion masks)**  
   - Source: T. Mendonça et al., *IEEE EMBC* (2013) (`https://doi.org/10.1109/EMBC.2013.6610779`).  
   - Place the 200 `.bmp` dermoscopic images in `data/ph2/images/` and official metadata table in `data/ph2/PH2_dataset.txt`.

---

## 4. Key Settings & Hyperparameters

| Component | Configuration |
|---|---|
| Backbone | `torchvision.models.efficientnet_b0` (`Dropout(0.4)` + `Linear(1280, 2)`) |
| Loss Function | Per-class `FocalLoss(alpha=0.75, gamma=2.0)` (3× malignant weight) |
| Optimizer & Schedule | `AdamW(lr=1e-4, weight_decay=1e-2)`, `CosineAnnealingLR`, AMP, Early Stopping (`patience=5` on Val ROC-AUC) |
| Preprocessing | EXIF fix → Laplacian sharpness check (`512 px`) → dark-vignette crop (`10%`) → square crop → adaptive DullRazor (`max_dim=640`) → `224×224` |
| Inference & Calibration | Batched **4× TTA** (orig, H-flip, V-flip, 180°) + **Temperature Scaling** (`T = 0.5998`, fitted on `val_df`) + Youden's $J$ threshold (`t = 0.286`, borderline `0.186`) |
| Visual Explainability (XAI) | `LayerCAM` on `model.features[-2]` (`eigen_smooth=True`) with automatic border-artifact check & `EigenCAM` fallback |

---

## 5. Reproducing All Results

### Run Automated Unit Tests (11 tests)
```powershell
python -m unittest discover -s tests -v
```

### Train the Model & Fit Calibration (`models/best_efficientnet_dullrazor.pth` + `models/calibration.json`)
```powershell
python -m src.train --epochs 15 --batch-size 32 --lr 1e-4 --alpha 0.75 --gamma 2.0 --seed 42
```
*(Optional A/B ablation flags: `--no-dullrazor`, `--use-color-constancy`, `--no-cache`.)*

### Evaluate on Internal HAM10000 Test Set (`n = 1,431`, 4× TTA)
```powershell
python -m src.evaluate
```

### Evaluate Zero-Shot on External PH² Dataset (`n = 200`, 4× TTA)
```powershell
python -m src.evaluate_ph2
```

### Launch the Local FastAPI Screening Dashboard
```powershell
python web_app.py
```
Open **http://127.0.0.1:8000** in your browser (supports drag-and-drop, `Ctrl+V` clipboard paste, Side-by-Side view, interactive Compare Slider, live Heatmap Blend, and 1-click PNG Report export).

---

## 6. Main Experimental Results

Evaluated on an **NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)** using the unified calibrated scale (`T = 0.5998`, `4× TTA`):

| Evaluation Split / Operating Point | ROC-AUC | PR-AUC | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| **HAM10000 Test** (`n = 1431`, `t = 0.500`) | **0.9078** | **0.6761** | 72.4% (64 FN) | 88.2% |
| **HAM10000 Test** (`n = 1431`, `t = 0.286`, val Youden's $J$) | **0.9078** | **0.6761** | **89.2%** (25 FN) | 76.0% |
| **HAM10000 Test** (`n = 1431`, `t = 0.250`, high-recall) | **0.9078** | **0.6761** | **92.2%** (18 FN) | 72.8% |
| **Zero-Shot PH²** (`n = 200`, `t = 0.286`, strict zero-shot) | **0.9406** | **0.8457** | 72.5% (11 FN) | **94.4%** |
| **PH² Post-Hoc Tuned** (`n = 200`, `t = 0.205`) | **0.9406** | **0.8457** | **85.0%** (6 FN) | 90.6% |

- **Probability Calibration:** Temperature Scaling (`T = 0.5998`) lowered Expected Calibration Error (**ECE**) from **`0.1205` → `0.0882`** and Brier Score from `0.1043` → `0.0986`.
- **PH² Clinical Separation (`t = 0.286`):** Common Nevus (`n = 80`) averaged `3.9%` risk with **0/80 (0.0%) false positives**; Atypical Nevus (`n = 80`) averaged `11.8%`; Melanoma (`n = 40`) averaged `49.7%`.
- **XAI Spatial Alignment (PH² expert masks):** **Pointing Game Accuracy = `98.5%` (197/200)** overall and **`95.0%` (38/40)** on melanomas (Mean IoU `0.298`). `LayerCAM` succeeded on **29/29** flagged melanomas with **0 border fallbacks**.
- **End-to-End GPU Latency:** **Mean `135.1 ms`** (median `126.2 ms`, p95 `213.0 ms`) across 195 timed runs.
- **Negative Result (Ablation):** Adding Shades of Gray color constancy *degraded* performance on both HAM10000 (`0.9078 → 0.8897`) and PH² (`0.9406 → 0.8780`) by washing out diagnostic melanoma pigment hues, so it is disabled by default (`--use-color-constancy` opt-in).

---

## 7. Credits, AI Disclosure & Disclaimer

- **Reused Data & Libraries:** HAM10000 (ISIC Archive), PH² Dataset (ADDI Project), `torchvision` EfficientNet-B0 pretrained weights, OpenCV, `scikit-learn`, `pytorch-grad-cam`, and FastAPI.
- **AI Assistance Disclosure:** Generative AI coding/writing tools (Antigravity / Gemini) were used to assist with code refactoring, unit test scaffolding, FastAPI UI implementation, and LaTeX/documentation formatting. All training runs, evaluations, A/B decisions, and metric verifications were executed and verified locally by the author.
- **Medical Disclaimer:** SkinLesionAI is a research prototype for preliminary dermoscopic screening only. It does not provide a medical diagnosis and does not replace an in-person dermatologist consultation.
