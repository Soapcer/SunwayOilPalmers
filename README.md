# Group 6 — SunwayOilPalmers | BAI1033 Final Project
## Automated Oil Palm Fruit Ripeness Classification Using Fully Connected Neural Networks

**Course:** BAI1033 Foundations of Machine Learning (September 2026 Semester, Sunway University)  
**Team Members:**
- Kan Yu Zhe (`24073819`)
- Yeoh Jun Hao (`24067704`)
- Alvin Lim Jun Yi (`24079469`)

**Dataset:** [Ripeness of Oil Palm Fruit (Kaggle — ramadanizikri112)](https://www.kaggle.com/datasets/ramadanizikri112/ripeness-of-oil-palm-fruit)  
**Stakeholders:** Kuala Lumpur Kepong Berhad (KLK), IOI Corporation Berhad, SDG Guthrie (Sime Darby Plantation), Johor Plantations Group Berhad (JPG), Hap Seng Plantations Holdings Bhd

---

## Project Deliverables & Structure

```text
SunwayOilPalmers/
├── Group6_SunwayOilPalmers_FinalProjectReport.ipynb  # Analytical Report (15%) — 6 sections, Restart & Run All verified
├── Group6_SunwayOilPalmers_FinalProjectApp.py        # Interactive Medium (10%) — 6-story-page Streamlit App
├── oil_palm_ml.py                                    # Reusable preprocessing, PyTorch Dense MLP, training & checkpoint module
├── train_and_export.py                               # End-to-end reproducible experiment & artifact export script
├── requirements.txt                                  # Python dependencies (local & Streamlit Community Cloud)
└── artifacts/                                        # Precomputed results, saved PyTorch checkpoint & gallery thumbnails
    ├── best_mlp_model.pt                             # Saved Tuned Regularized Dense MLP (256->128->3) + scaler
    ├── baseline_logreg.joblib                        # Saved Multinomial Logistic Regression baseline
    ├── precomputed_results.json                      # CV metrics, test metrics, diagnosis curves, PCA/K-Means stats
    ├── embeddings_and_pca.npz                        # Precomputed PCA projections & probabilities
    └── gallery/                                      # Lightweight thumbnails for instant (<1s) Streamlit UI
```

---

## Key Empirical Results

| Model | 5-Fold CV Accuracy (Mean ± SD) | 5-Fold CV Macro-F1 (Mean ± SD) | Held-Out Test Accuracy | Held-Out Test Macro-F1 | Test CE Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline: Multinomial Logistic Regression** (`C=0.001`) | `72.26% ± 3.62%` | `72.78% ± 3.49%` | `72.65%` | `73.22%` | `0.627` |
| **Unregularized Dense MLP** (`512→256→3`, no reg) | `76.35% ± 2.99%` | `76.90% ± 2.70%` | `74.69%` | `75.03%` | `1.624` |
| **Tuned Regularized Dense MLP** (`256→128→3`, Dropout `0.4`, AdamW L2 `2e-2`, Early Stopping) | **`79.42% ± 2.62%`** | **`79.86% ± 2.58%`** | **`75.92%`** | **`76.41%`** | **`0.588`** |

- **Data Audit:** Removed **158 duplicate images** (156 exact MD5 + 2 pixel-identical, including 119 in *Unripe*) and safely handled **63 malformed EXIF headers** across 1,380 raw images → **1,222 clean unique images** (`341 Unripe`, `441 Ripe`, `440 Overripe`).
- **Unsupervised Insight (PCA + K-Means, `k=3`):** Switching from raw pixel space to the MLP's penultimate hidden layer tripled clustering alignment (`ARI 0.093 → 0.309`, `Purity 51.8% → 69.0%`).

---

## Running Locally

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Interactive Streamlit Story App (Instant Startup — Uses Saved Artifacts)
```powershell
streamlit run Group6_SunwayOilPalmers_FinalProjectApp.py
```

### 3. Re-Run the Analytical Report Notebook (`Restart & Run All`)
Ensure the Kaggle dataset is extracted under `data/extracted/{Belum Masak, Masak, Terlalu Masak}/`, then open:
```powershell
jupyter notebook Group6_SunwayOilPalmers_FinalProjectReport.ipynb
```
Or regenerate all models and precomputed artifacts from scratch via:
```powershell
python train_and_export.py
```

---

## Deploying to Streamlit Community Cloud (Free Live Link)
1. Push this repository (including `artifacts/` and `requirements.txt`, excluding `data/` via `.gitignore`) to GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io), select your repository, and set **Main file path** to:
   `Group6_SunwayOilPalmers_FinalProjectApp.py`
3. Deploy — the app loads the saved PyTorch model and precomputed artifacts directly from `artifacts/` with `<1s` page response times.
