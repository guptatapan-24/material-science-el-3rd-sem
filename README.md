# Physics-Informed Multi-Dataset Learning for Remaining Useful Life Prediction of Lithium-Ion Batteries

> **Authors:** Tapan Gupta, Yuvraj Pratap Singh, Raghav Kumara Krishnan, Priyansh Gupta  
> **Advisors:** Gangadhar Angadi, Roopa T S  
> **Institution:** RV College of Engineering, Bengaluru, India

---

## Overview

This repository contains the implementation of a **production-ready Battery RUL Prediction System** that combines physics-informed data augmentation with multi-dataset learning to accurately predict the Remaining Useful Life (RUL) of lithium-ion batteries — a critical requirement for safe, cost-effective EV fleet management.

Purely data-driven models trained on a single aging dataset often suffer from **prediction collapse**, especially in early-life and out-of-distribution regimes. This work addresses that limitation through a physics-informed augmentation strategy, yielding dramatic accuracy improvements over a NASA-only baseline.

**Key Result (XGBoost):**

| Metric | V1 (Baseline) | V2 (Physics-Augmented) |
|--------|--------------|------------------------|
| MAE    | 66.70 cycles | **5.06 cycles**        |
| RMSE   | 99.05 cycles | **9.99 cycles**        |
| R²     | −0.3306      | **0.9865**             |
| Early-Life MAE | 142.19 cycles | **6.88 cycles** |

---

## Table of Contents

- [Background](#background)
- [Datasets](#datasets)
- [Methodology](#methodology)
- [System Architecture](#system-architecture)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Testing](#testing)
- [Sustainability Impact](#sustainability-impact)
- [Limitations and Future Work](#limitations-and-future-work)
- [Citation](#citation)

---

## Background

Lithium-ion batteries dominate EV cost and directly affect range, safety, and warranty. Predicting RUL — the number of discharge cycles remaining before a cell reaches end-of-life — is essential for predictive maintenance and second-life planning.

**End-of-life (EOL)** is defined as the cycle at which discharge capacity first falls below **80% of initial capacity**, consistent with the NASA Li-ion Battery Aging Dataset convention. RUL for each cycle is computed as `EOL_cycle − current_cycle`, with conservative linear extrapolation applied where the threshold was not observed within recorded cycles.

---

## Datasets

### NASA Li-ion Battery Aging Dataset (Primary)
- Source of **all RUL labels** used in training and evaluation
- 1,108 discharge-cycle measurements from 11 batteries: `B0005`, `B0006`, `B0007`, `B0018`, `B0042–B0048`
- Features: capacity, voltage, current, temperature, impedance, and engineered degradation indicators
- Characteristic range: ~50–170 cycles, 1.2–1.8 Ah capacity (mid-to-late life biased)

### CALCE Li-ion Dataset (Physics Sensitivity Extraction Only)
- 24 single-cycle profiles at varied temperatures and current amplitudes
- Used **only** to extract physics-based degradation sensitivities:
  - Voltage–temperature coefficient: ~**3 mV/°C** (~0.003 V/°C)
  - DOD efficiency loss coefficient: **8.7 × 10⁻⁴ per % DOD**
- Does **not** contribute any RUL labels

### Oxford & MATR1 (Statistical Reference Only)
- Synthetic statistical profiles (mean, std, percentile bounds) derived from published dataset characteristics
- Used exclusively in the **multi-dataset confidence module** for cross-dataset matching
- Not included in training or evaluation

---

## Methodology

### Model V1 — NASA-Only Baseline

Trained on 1,108 processed NASA discharge cycles using XGBoost, Random Forest, Linear Regression, and LSTM. Features include cycle index, normalized cycle count, capacity/SoH metrics, voltage/current/temperature statistics, impedance, and power/energy indicators.

V1 suffers from **prediction collapse**: current and temperature features are largely constant in the baseline generator, voltage features are deterministically derived from capacity fade causing strong collinearity, and Min–Max scaling compresses early-life signals — steering the ensemble toward near-constant mean predictions (prediction variance: 150.7).

### Phase 4 — Physics-Informed Augmentation (V2)

CALCE-derived sensitivities are encoded into **augmentation rules** that perturb NASA feature vectors to generate physically plausible variations across operating conditions:
- Voltage statistics are adjusted according to the 3 mV/°C temperature coefficient
- Temperature and capacity-related features are scaled using the DOD efficiency coefficient
- RUL labels remain exclusively tied to NASA ground truth — no synthetic labels are introduced

**Augmented dataset size:** 11,000 training samples + 2,750 validation samples

V2 hyperparameters (fixed, no search on validation): XGBoost — 150 estimators, max depth 6, learning rate 0.05, min child weight 3, L1/L2 regularization. Random Forest — 150 trees, max depth 12, min samples split 5, min samples leaf 2.

### Multi-Dataset Confidence Module (Phase 3.5)

Each inference input is compared against statistical profiles of NASA, CALCE, Oxford, and MATR1 to:
- Identify the dominant dataset match
- Infer lifecycle stage (early / mid / late)
- Produce a cross-dataset confidence score
- Flag out-of-distribution (OOD) inputs using 5th–95th percentile bounds from NASA training data

---

## System Architecture

```
┌─────────────────────┐        HTTP REST        ┌──────────────────────────┐
│   Streamlit Frontend │ ◄─────────────────────► │     FastAPI Backend      │
│                     │                          │                          │
│  • RUL Prediction   │                          │  • Predictor (V1 / V2)  │
│  • What-If Analysis │                          │  • Distribution Validator│
│  • Dataset Stats    │                          │  • Multi-Dataset Manager │
│  • Batch Inference  │                          │  • OOD Detection         │
│  • Evaluation View  │                          │  • Batch CSV Inference   │
└─────────────────────┘                          └──────────────────────────┘
```

- **Decoupled client–server design**: no model inference on the frontend
- **Stateless backend**: all models loaded into memory at startup; horizontally scalable
- **Sub-100 ms inference latency** on CPU for single predictions
- Endpoints: single prediction, batch CSV, dataset statistics, model metadata, Phase 5 evaluation

### Inference Pipeline

1. User provides: voltage, current, temperature, cycle count, capacity
2. Backend reconstructs feature vector (capacity ratio, capacity fade, impedance estimates, voltage slope, temperature rise, power/energy quantities)
3. Version-specific scaler applied → model inference (V1 or V2)
4. RUL clipped to non-negative → mapped to health band (Healthy / Moderate / Critical)
5. Output augmented with OOD status, lifecycle stage, and confidence analysis

---

## Results

Phase 5 evaluation is conducted on **2,769 held-out NASA validation samples** (augmented = false, preventing leakage).

### Overall Metrics

| Model | Version | MAE (cycles) | RMSE (cycles) | R² | Pred. Variance |
|-------|---------|-------------|--------------|-----|----------------|
| XGBoost | V1 | 66.70 | 99.05 | −0.3306 | 150.69 |
| XGBoost | **V2** | **5.06** | **9.99** | **0.9865** | 6883.17 |
| Random Forest | V1 | — | — | negative | low |
| Random Forest | **V2** | **7.68** | **15.36** | **0.9627** | — |
| Linear Regression | V1 | — | — | near-zero | ~0 |
| Linear Regression | **V2** | 38.96 | 51.10 | 0.5871 | — |

### Lifecycle-Stage MAE (XGBoost)

| Stage | V1 | V2 |
|-------|-----|-----|
| Early Life (RUL > 100) | 142.19 | **6.88** |
| Mid Life (30–100) | 36.58 | **7.42** |
| Late Life (RUL < 30) | 7.67 | **2.78** |

### Statistical Significance

Bootstrap testing (500 resamples, XGBoost):
- MAE improvement 95% CI: **59.15 – 64.09 cycles** (strictly positive)
- RMSE improvement 95% CI: **86.00 – 91.99 cycles** (strictly positive)

---

## Installation

```bash
# Clone the repository
git clone https://github.com/guptatapan-24/material-science-el-3rd-sem.git
cd material-science-el-3rd-sem

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements (core)

- Python 3.11.5 (see `runtime.txt`)
- `xgboost`, `scikit-learn`, `pandas`, `numpy`
- `fastapi`, `uvicorn`
- `streamlit`
- `scipy` (bootstrap testing)

---

## Usage

### Start the Backend

```bash
python -m uvicorn backend.server:app --reload --host 127.0.0.1 --port 8001
```

### Start the Frontend

```bash
python -m streamlit run app.py
```

The Streamlit frontend connects to `http://localhost:8001` by default. Set
`BACKEND_URL` to the deployed FastAPI URL when the backend runs on another host.

### Single Prediction (API)

```bash
curl -X POST http://localhost:8001/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "voltage": 3.8,
    "current": -1.5,
    "temperature": 25.0,
    "cycle": 80,
    "capacity": 1.6
  }'
```

### Batch Prediction

Upload a CSV file via the Streamlit interface or the `/predict/batch` endpoint. The CSV should contain columns: `voltage`, `current`, `temperature`, `cycle_count`, `capacity`.

### Compare V1 vs V2

Enable comparison mode in the UI or pass `"compare": true` in the API request to receive side-by-side predictions from both model versions.

---

## Project Structure

```
├── data/
│   ├── nasa/                  # Processed NASA discharge cycles
│   └── calce/                 # CALCE single-cycle profiles
├── models/
│   ├── v1/                    # NASA-only baseline models (versioned artifacts)
│   └── v2/                    # Physics-augmented models (versioned artifacts)
├── training/
│   ├── phase4_augmentation.py # CALCE sensitivity extraction + augmentation pipeline
│   └── train.py               # Model training scripts
├── backend/
│   ├── main.py                # FastAPI application
│   ├── predictor.py           # Centralized predictor (V1/V2)
│   ├── validator.py           # OOD and distribution validation
│   └── dataset_stats.py       # Multi-dataset statistics manager
├── frontend/
│   └── app.py                 # Streamlit UI
├── tests/
│   ├── backend/               # API and model tests
│   └── frontend/              # UI rendering tests
├── artifacts/
│   └── calce_sensitivities.json  # Versioned CALCE-derived coefficients
└── README.md
```

---

## Testing

A structured testing and verification strategy covers:

**Backend tests:** health/capability endpoints, dataset statistics, single and batch predictions, OOD detection, multi-dataset behavior

**Frontend tests:** prediction rendering, confidence indicators, batch tables, what-if analysis, export functions

**Phase 3.5 scenario tests:** verify correct dominant dataset assignment — early-life inputs → CALCE, mid-life → Oxford, high-capacity long-cycle → MATR1, late-life → NASA

```bash
# Run all tests
pytest tests/

# Backend only
pytest tests/backend/

# Frontend only
pytest tests/frontend/
```

---

## Sustainability Impact

Accurate RUL prediction enables operators to avoid premature battery replacement, identify genuinely end-of-life units, and plan second-life or recycling pathways more effectively. The system includes a sustainability tracking module with scenario-based estimates: deferring unnecessary replacements can reduce e-waste by approximately **20%** for a fleet segment while lowering associated CO₂ emissions and replacement costs.

*These figures are indicative estimates from the analytics workflow, not measured lifecycle studies.*

---

## Limitations and Future Work

**Current limitations:**
- All RUL labels are sourced exclusively from the NASA dataset; chemistry and operating regime generalization is limited
- Oxford and MATR1 are represented by synthetic statistical profiles only — their raw data is not used for training
- The system operates on offline/batch inputs and is not yet integrated into a real-time BMS environment

**Planned future work:**
- Incorporate raw Oxford and MATR1 datasets into the training pipeline
- Extend to k-fold and cross-dataset validation
- Integrate the backend into real-time BMS environments
- Expand to additional battery chemistries and form factors
- Implement formal uncertainty quantification over the existing confidence mechanisms

---

## Citation

If you use this work, please cite:

```bibtex
@article{gupta2025battery,
  title={Physics-Informed Multi-Dataset Learning for Remaining Useful Life Prediction of Lithium-Ion Batteries},
  author={Gupta, Tapan and Singh, Yuvraj Pratap and Krishnan, Raghav Kumara and Gupta, Priyansh and Angadi, Gangadhar and T S, Roopa},
  institution={RV College of Engineering, Bengaluru, India},
  year={2025}
}
```

---

## References

1. L. Heng et al., "Fault prognosis of Li-ion batteries in electric vehicles," *J. Energy Storage*, vol. 116, 2025.
2. B. Saha and K. Goebel, "Battery data set," NASA Ames Prognostics Data Repository, 2007.
3. K. A. Severson et al., "Data-driven prediction of battery cycle life before capacity degradation," *Nature Energy*, vol. 4, pp. 383–391, 2019.
4. F. Wang et al., "Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis," *Nat. Commun.*, vol. 15, p. 4332, 2024.
5. W. Deng et al., "A generic physics-informed machine learning framework for battery remaining useful life prediction," *Applied Energy*, vol. 384, p. 125314, 2025.

---

*Department of Computer Science and Engineering, RV College of Engineering, Bengaluru, India*
