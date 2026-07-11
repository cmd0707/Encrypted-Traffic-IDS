# Encrypted Traffic Analysis for Malware Detection using Deep Neural Networks

**Summer Internship Project — IIITDM Kancheepuram**
**Model:** Attention-augmented Bidirectional LSTM (Attention-BiLSTM)
**Dataset:** HIKARI-2021 (Encrypted Network Traffic Flow Dataset)

---

## 1. Overview

Modern network traffic is overwhelmingly encrypted (TLS/HTTPS), which blinds traditional signature- and payload-inspection-based Intrusion Detection Systems (IDS). This project builds a **Deep Neural Network-based Encrypted Traffic Analysis (ETA)** pipeline that detects malicious traffic **without decrypting payloads**, relying purely on statistical **flow-level features** (packet timing, size, header, window, and flag statistics) extracted from encrypted sessions.

The core model is an **Attention-BiLSTM**: a Bidirectional LSTM stack that models sequential/contextual dependencies across a flow's feature vector, followed by a **Multi-Head Self-Attention** layer that lets the network learn *which* features are most discriminative for a given flow, before a dense classification head produces the final prediction.

The project currently implements and evaluates the **binary classification task** (Benign vs. Attack), with the full pipeline also engineered to support **multiclass classification** (per attack-category) using the same architecture.

---

## 2. Objectives

- Detect malicious network flows from **encrypted traffic metadata only** (no payload decryption).
- Design and train a promising Deep Neural Network (BiLSTM + Self-Attention) suited to tabular, flow-based traffic features.
- Handle real-world challenges inherent to network intrusion datasets:
  - Severe **class imbalance** (attacks are rare relative to benign/background traffic).
  - High-dimensional, **redundant/noisy features** (87 raw columns).
  - **Label ambiguity** (raw dataset has 3 label values that must be correctly remapped).
- Benchmark model performance using standard IDS evaluation metrics (Accuracy, Precision, Recall, F1, Confusion Matrix) with **cross-validation** for robustness.

---

## 3. Dataset — HIKARI-2021

[HIKARI-2021](https://zenodo.org/records/5199540) is a labeled dataset of **encrypted network flows** built specifically for benchmarking ML/DL-based intrusion detection on HTTPS/TLS traffic. It captures both benign application traffic and several attack categories, with flows summarized using **CICFlowMeter-style statistical features** (no raw payload is required).

| Property | Value |
|---|---|
| Total flows | 555,278 |
| Raw feature columns | 87 |
| Raw `Label` values | `0` = Benign, `1` = Attack, `2` = Background |
| `attack_category` classes | Benign, Background, Probing, Bruteforce, Bruteforce-XML, XMRIGCC CryptoMiner |
| Missing values | 0 |
| File | `ALLFLOWMETER_HIKARI2021.csv` |

### 3.1 Label Remapping (Binary Task)

The raw `Label` column is **not** binary — it has 3 distinct values. For the binary detection task, `Background` traffic is treated as non-malicious and merged with `Benign`:

```
Label == 0 (Benign)      -> 0 (Benign)
Label == 2 (Background)  -> 0 (Benign)
Label == 1 (Attack)      -> 1 (Attack)
```

| Class | Count | % |
|---|---|---|
| Benign (0) | 517,582 | 93.2% |
| Attack (1) | 37,696 | 6.8% |
| **Imbalance ratio** | **≈ 13.7 : 1** | |

![EDA Overview](assets/eda_overview.png)
*Left: raw 3-class `Label` distribution. Middle: fine-grained `attack_category` distribution (Probing, Bruteforce, Bruteforce-XML, XMRIGCC CryptoMiner are the true attack subtypes). Right: final binary distribution after Background→Benign remapping.*

---

## 4. Methodology / Pipeline

```
Raw CSV (555,278 × 87)
        │
        ▼
  Data Cleaning        → drop CSV index artifacts, identifier columns (uid, originh, responh)
                          to prevent data leakage; drop duplicates; Inf → NaN → median impute
        │
        ▼
  Label Engineering     → binary label (Background→Benign) + multiclass label (attack_category)
        │
        ▼
  Min-Max Scaling       → all numeric features scaled to [0, 1]
        │
        ▼
  Feature Selection     → ANOVA F-test (SelectKBest), k tuned via 3-fold CV with RandomForest
        │                  over k ∈ {20, 25, 30, 35, 40, 50}; best k selected on CV accuracy
        ▼
  Train / Test Split    → 80% / 20%, stratified on label
        │
        ▼
  Class Imbalance Fix   → SMOTEENN (SMOTE oversampling + Edited Nearest Neighbours cleaning)
                          applied to TRAINING data only — test set is never touched
        │
        ▼
  Attention-BiLSTM       → 5-fold Stratified Cross-Validation training
        │
        ▼
  Evaluation on
  held-out Test Set     → Accuracy, Precision, Recall, F1, Confusion Matrix
```

### 4.1 Data Cleaning

- Dropped CSV index artifacts (`Unnamed: 0`, `Unnamed: 0.1`).
- Dropped identifier/IP columns (`uid`, `originh`, `responh`) — these are session identifiers, not traffic behavior features, and including them risks data leakage / poor generalization.
- Removed duplicate rows.
- Converted infinite values (from ratio-based features) to `NaN`, then imputed with the column median.
- Near-zero-variance columns were **retained** (not manually dropped) — the downstream ANOVA F-test naturally de-prioritizes them.

### 4.2 Feature Scaling

All numeric features were scaled with **Min-Max normalization** to `[0, 1]`, which is important for LSTM-based networks that are sensitive to input feature magnitude.

### 4.3 Feature Selection — ANOVA F-Test

Rather than fixing an arbitrary number of input features, **k was empirically tuned**: for each candidate `k ∈ {20, 25, 30, 35, 40, 50}`, the top-`k` ANOVA F-test features were selected and scored with a 3-fold cross-validated Random Forest. The `k` yielding the best mean CV accuracy was selected as the final feature-set size for the DNN.

![Feature Importance](assets/feature_importance.png)
*Top features by ANOVA F-score. Backward-direction window/header size statistics (`bwd_init_window_size`, `bwd_header_size_max/min`), forward payload statistics, and TCP flag counts (`flow_RST_flag_count`, `flow_SYN_flag_count`, `flow_FIN_flag_count`) are the most discriminative signals — consistent with the intuition that attack/scan traffic produces distinctive handshake and payload-shape patterns even when content is encrypted.*

### 4.4 Class Imbalance — SMOTEENN

Given the ~13.7:1 Benign:Attack imbalance, **SMOTEENN** (a hybrid over/under-sampling method) was applied to the **training split only**:
- **SMOTE** synthetically oversamples the minority (Attack) class by interpolating between existing minority samples.
- **Edited Nearest Neighbours (ENN)** then removes noisy/ambiguous samples near the class boundary, cleaning up overlap introduced by oversampling.

The test set is held out **untouched** by resampling to ensure evaluation reflects real-world class distribution.

Class weights (`sklearn.utils.class_weight`, `balanced`) were additionally passed to the Keras `.fit()` call as a second layer of imbalance mitigation during training.

---

## 5. Model Architecture — Attention-BiLSTM

Tabular flow features are reshaped into a pseudo-sequence and passed through a stacked BiLSTM encoder with a self-attention refinement layer:

```
Input (N selected features)
        │
   Reshape → (features, 1)                     # treat each feature as a "timestep"
        │
   Bidirectional LSTM (128 units, return_sequences=True)
        │  dropout=0.2, recurrent_dropout=0.1
   BatchNormalization
        │
   Bidirectional LSTM (64 units, return_sequences=True)
        │  dropout=0.2, recurrent_dropout=0.1
   BatchNormalization
        │
   Multi-Head Self-Attention (4 heads, key_dim=32, dropout=0.1)
        │
   Residual Add + LayerNormalization
        │
   GlobalAveragePooling1D
        │
   Dense(128, relu) → Dropout(0.4)
   Dense(64,  relu) → Dropout(0.3)
        │
   Dense(1, sigmoid)     ← Binary output (Benign / Attack)
   [Dense(num_classes, softmax) for the multiclass variant]
```

**Design rationale:**
- **BiLSTM** captures contextual/co-occurrence relationships across the selected feature set in both directions, rather than treating each feature independently as a plain MLP would.
- **Multi-Head Self-Attention** lets the model dynamically weight the most informative features per-sample, improving interpretability and robustness over a fixed feature contribution.
- **Residual connection + LayerNorm** stabilizes gradient flow between the recurrent and attention blocks.
- **BatchNorm + Dropout (0.2–0.4)** throughout to control overfitting given the high representational capacity of the model relative to a tabular feature set.

### 5.1 Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam (`lr = 1e-3`) |
| Loss | Binary Crossentropy |
| Batch size | 512 |
| Max epochs | 50 (early-stopped) |
| Cross-validation | 5-fold Stratified K-Fold on the resampled training set |
| Callbacks | `EarlyStopping` (patience=5, `val_loss`), `ReduceLROnPlateau` (factor=0.5, patience=3), `ModelCheckpoint` (best `val_accuracy`) |
| Class weighting | `sklearn` balanced class weights |
| Seed | 42 (NumPy + TensorFlow) |

![Training Curves](assets/binary_training_curves.png)
*Loss and accuracy curves for the final CV fold. Training loss/accuracy converge smoothly; validation curves show the fold-to-fold instability typical of a highly imbalanced minority class combined with an aggressive resampling strategy — motivating the early-stopping + checkpoint-on-best-val-accuracy strategy used to select the final deployed weights, and pointing to variance-reduction as a key next step (see §8).*

---

## 6. Results — Binary Classification (Held-Out Test Set)

![Confusion Matrix](assets/binary_confusion_matrix.png)

| | Predicted Benign | Predicted Attack |
|---|---|---|
| **Actual Benign** | 83,043 (TN) | 14,402 (FP) |
| **Actual Attack** | 907 (FN) | 6,599 (TP) |

| Metric | Benign | Attack | Macro Avg |
|---|---|---|---|
| Precision | 0.989 | 0.314 | 0.652 |
| Recall | 0.852 | 0.879 | 0.866 |
| F1-score | 0.916 | 0.463 | 0.689 |

**Overall Accuracy ≈ 85.4%**

**Interpretation:**
- **Recall on Attack (≈ 88%)** is high — the model successfully flags the large majority of true malicious flows, which is the priority metric for an IDS (missed attacks are far costlier than false alarms).
- **Precision on Attack (≈ 31%)** is comparatively low, i.e. a meaningful number of benign flows are flagged as attacks (14,402 FP). This is a direct consequence of prioritizing recall via SMOTEENN + class weighting on a strongly imbalanced dataset, and is a known trade-off region for this class of models.
- This precision/recall trade-off is the primary target for the tuning work outlined in §8 (decision-threshold calibration, cost-sensitive loss tuning, richer feature sets for the multiclass variant to disambiguate attack sub-types).

---

## 7. Repository Structure

```
.
├── README.md
├── notebook.ipynb                  # Full end-to-end pipeline (EDA → preprocessing → model → evaluation)
├── data/
│   └── ALLFLOWMETER_HIKARI2021.csv # HIKARI-2021 dataset (not included; see §9)
├── models/
│   └── best_binary_model.keras     # Best checkpointed Attention-BiLSTM weights
└── assets/
    ├── eda_overview.png
    ├── feature_importance.png
    ├── binary_training_curves.png
    └── binary_confusion_matrix.png
```

---

## 8. Limitations & Future Work

- **Precision–recall trade-off:** current threshold (0.5) favors recall; a precision-oriented threshold sweep / PR-AUC-based threshold selection should be added.
- **Validation instability across folds** (see training curves) suggests exploring: smaller learning rate with cosine decay, stronger regularization (L2 on LSTM kernels), or a less aggressive resampling ratio (e.g., SMOTE-only vs. SMOTEENN) to reduce noise injected near the decision boundary.
- **Multiclass extension:** the pipeline and `build_attention_bilstm(..., task='multiclass')` scaffold already support per-category classification (Probing / Bruteforce / Bruteforce-XML / XMRIGCC CryptoMiner); training and evaluation on this branch is a natural next milestone.
- **Baseline comparisons:** benchmarking against classical ML (Random Forest, XGBoost) and simpler DNNs (plain MLP, 1D-CNN) on the same selected feature set would contextualize the BiLSTM+Attention gain.
- **Real-time/streaming deployment:** current pipeline is offline/batch; adapting to online flow-by-flow inference for live NIDS deployment is future scope.
- **Explainability:** attention weights can be extracted and visualized per-flow to provide analyst-facing explanations for why a flow was flagged — not yet implemented.

---

## 9. Reproducing the Results

### 9.1 Environment

```bash
pip install -U scikit-learn imbalanced-learn tensorflow matplotlib seaborn pandas numpy
```

| Library | Purpose |
|---|---|
| `tensorflow` / `keras` | Attention-BiLSTM model definition & training |
| `scikit-learn` | Scaling, ANOVA feature selection, splitting, metrics |
| `imbalanced-learn` | SMOTEENN class imbalance handling |
| `pandas`, `numpy` | Data loading & manipulation |
| `matplotlib`, `seaborn` | EDA and result visualizations |

### 9.2 Dataset Setup

1. Download `ALLFLOWMETER_HIKARI2021.csv` from the [HIKARI-2021 Zenodo record](https://zenodo.org/records/5199540) (or the mirrored Kaggle dataset used in this project).
2. Place it at `data/ALLFLOWMETER_HIKARI2021.csv`, or update `DATA_PATH` in the notebook.

### 9.3 Run

```bash
jupyter notebook notebook.ipynb
```
Run cells top-to-bottom: EDA → cleaning → label engineering → scaling → ANOVA feature selection → train/test split → SMOTEENN → Attention-BiLSTM training (5-fold CV) → test-set evaluation.

---

## 10. Tech Stack

`Python 3.12` · `TensorFlow / Keras` · `scikit-learn` · `imbalanced-learn` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn`

---

## 11. Acknowledgements

- **Dataset:** HIKARI-2021, an encrypted-traffic intrusion detection dataset.
- **Institution:** Indian Institute of Information Technology, Design and Manufacturing (IIITDM), Kancheepuram — Summer Internship Program.

---

