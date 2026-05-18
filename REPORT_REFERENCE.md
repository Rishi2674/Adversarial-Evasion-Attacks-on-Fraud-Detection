# Report Reference: White-Box Adversarial Evasion on Fraud Detection

**Purpose:** Use this document as the single reference to write a full project report in the same format as the project PDF. It covers every phase, all mathematics, and short explanations of each method. No nuances are omitted.

---

## 1. Executive Summary

- **What the project does:** End-to-end inference-time **white-box adversarial attack** framework on a **financial fraud detection** model. Attackers with full model access craft small input perturbations so that **fraudulent** transactions are classified as **legitimate**.
- **Attacks:** **FGSM** (Fast Gradient Sign Method) and **PGD** (Projected Gradient Descent), with **feature-bound projection** so perturbed inputs stay in valid ranges.
- **Defenses:** (1) **Adversarial training**, (2) **Gradient regularization**, (3) **Adversarial example detector** (binary classifier: clean vs adversarial).
- **Deliverables:** Trained models (baseline, adversarial, gradreg), attack engine, constraint projection, detector, **Streamlit + Plotly dashboard** (attack strength ε, FGSM/PGD, live probabilities, feature deltas, ASR/Recall/evasion vs ε, defense comparison, transfer heatmap, shadow-model comparison), **e2e test** (OpenML data → train → attack → experiment → detector).

---

## 2. Background and Motivation

- **Context:** ML models are used in production for fraud detection; they assume **benign** inputs at inference.
- **Threat:** **White-box evasion** assumes the attacker knows the model (parameters and architecture) and can compute **gradients with respect to inputs**. They change transaction features in the direction that **reduces** the model's fraud score.
- **Black-box extension:** Transfer attacks assume the attacker crafts adversarial examples on one model and tests them on another. A shadow-model setting trains a substitute on the same data distribution, generates adversarial examples on the substitute, and measures transfer to the real target.
- **Goal:** Study this vulnerability in a controlled way: same pipeline (data → model → attack → projection → metrics) and compare defenses, transferability, and shadow-model robustness.

---

## 3. Threat Model

**Capabilities:**
- Full access to model parameters and architecture.
- Can compute \( \nabla_x L(x, y) \) (gradient of loss w.r.t. input).
- Can modify features only within **realistic bounds** (and optionally leave some features **immutable**).
- Cannot retrain the model or change labels.

**Objective:**
- Turn a **fraud** sample into a **legitimate** prediction.
- Keep perturbation **small** (e.g. \( \|\delta\|_\infty \leq \varepsilon \) or \( \|\delta\|_2 \) bounded).
- Keep perturbed features **realistic** (within \([x_{\min}, x_{\max}]\) per feature).

**Constraints:**
- **Norm:** \( \|\delta\|_\infty \leq \varepsilon \) (and/or L2).
- **Feature box:** \( x_{\text{adv}} \in [x_{\min}, x_{\max}]^D \) (per-feature min/max from training data; optionally expanded by a fraction for large ε).
- **Immutable features:** Optional boolean mask; perturbed dimensions can be forced to stay at original values.

---

## 4. System Architecture

**Layers:**
1. **Data processing** – Load (synthetic / OpenML / CSV), stratify split, optional balancing (undersample / SMOTE / class weight), **StandardScaler**, feature bounds from training set.
2. **Baseline fraud model** – **MLP** (PyTorch): input → hidden layers (ReLU, dropout) → linear → sigmoid → P(fraud).
3. **White-box attack engine** – Gradient of BCE w.r.t. input; **FGSM** (one step) and **PGD** (iterative + projection).
4. **Constraint projection** – Clip \( x + \delta \) to \([x_{\min}, x_{\max}]\); optional L∞ cap on \( \delta \); optional immutable-feature mask.
5. **Defense layer** – Adversarial training, gradient regularization, adversarial detector (RandomForest on (P(fraud), \(\|\nabla_x L\|\))).
6. **Black-box evaluation layer** – Transfer attack matrix and shadow-model attacks that measure how adversarial examples move across models trained on the same data.
7. **Visualization** – Streamlit dashboard: cleaner grouped layout, ε slider, FGSM/PGD, defense model choice, single attack + full experiment (ASR, evasion, recall, prob reduction vs ε), transfer heatmap, and shadow-model comparison.

**Pipeline (high level):**  
Fraud model → input → gradient → perturbation → projection → inference → metrics → (optional) detector.

---

## 5. Mathematical Formulation

### 5.1 Notation

- \( f(x; \theta) \): fraud detection model; output = **P(fraud)** ∈ [0, 1].
- \( x \in \mathbb{R}^D \): input feature vector (e.g. transaction features).
- \( y \in \{0,1\} \): true label (0 = legitimate, 1 = fraud).
- \( \theta \): model parameters (MLP weights/biases).

### 5.2 Binary cross-entropy loss

\[
\mathcal{L}(x, y) = -\bigl[ y \log f(x) + (1-y) \log(1 - f(x)) \bigr].
\]

- For a **single** sample: \( \mathcal{L} = -\log f(x) \) if \( y=1 \), and \( \mathcal{L} = -\log(1-f(x)) \) if \( y=0 \).
- **Evasion:** We want to **lower** P(fraud), i.e. lower \( f(x) \). So we minimize \( \mathcal{L}(x, 0) = -\log(1 - f(x)) \); minimizing it pushes \( f(x) \) down. The implementation uses **target \( y = 0 \)** when computing the attack gradient.

### 5.3 Gradient of loss w.r.t. input

\[
g = \nabla_x \mathcal{L}(x, y) \in \mathbb{R}^D.
\]

- Computed by backprop through \( f(x) \). In code: `binary_cross_entropy(model(x), y).backward()` then read `x.grad`.
- For **evasion** we use \( y = 0 \), so \( \mathcal{L}(x, 0) = -\log(1-f(x)) \), and \( g \) points in the direction that **increases** \( \mathcal{L}(x,0) \); moving along \( -g \) **decreases** \( f(x) \).

### 5.4 FGSM (Fast Gradient Sign Method)

One-step attack with L∞ constraint:

\[
x_{\text{adv}} = x - \varepsilon \cdot \operatorname{sign}\bigl(\nabla_x \mathcal{L}(x, y_{\text{target}})\bigr).
\]

- **Evasion:** \( y_{\text{target}} = 0 \), so \( x_{\text{adv}} = x - \varepsilon \operatorname{sign}(g) \). Then **project** to feature bounds:
  \[
  x_{\text{adv}} \leftarrow \operatorname{clip}\bigl(x_{\text{adv}};\, x_{\min}, x_{\max}\bigr).
  \]
- \( \varepsilon \): attack strength (L∞ radius).

### 5.5 PGD (Projected Gradient Descent)

Iterative FGSM with projection each step and L∞ cap on total perturbation:

- Initialize: \( x^{(0)} = x \).
- For \( t = 0, 1, \ldots, T-1 \):
  \[
  \tilde{x}^{(t+1)} = x^{(t)} - \alpha \cdot \operatorname{sign}\bigl(\nabla_x \mathcal{L}(x^{(t)}, y_{\text{target}})\bigr),
  \]
  \[
  \tilde{x}^{(t+1)} \leftarrow \operatorname{clip}\bigl(\tilde{x}^{(t+1)};\, x_{\min}, x_{\max}\bigr),
  \]
  \[
  \delta^{(t+1)} = \operatorname{clip}\bigl(\tilde{x}^{(t+1)} - x;\, -\varepsilon, \varepsilon\bigr),\qquad
  x^{(t+1)} = \operatorname{clip}\bigl(x + \delta^{(t+1)};\, x_{\min}, x_{\max}\bigr).
  \]
- \( \alpha \): step size (e.g. \( \varepsilon/2 \)); \( T \): number of steps (e.g. 7–10).
- Final \( x_{\text{adv}} = x^{(T)} \).

### 5.6 Constraint projection (feature bounds)

\[
x_{\text{adv}} = \max\bigl(\min(x_{\text{adv}}, x_{\max}), x_{\min}\bigr),
\]
applied per dimension. Optional **expanded bounds** for experiments: \( x_{\min} - \eta \cdot \text{span} \), \( x_{\max} + \eta \cdot \text{span} \) (e.g. \( \eta = 0.2 \)) so that at large ε the attack is not over-clipped back into the "fraud" region.

### 5.7 Robust optimization (adversarial training)

\[
\min_\theta \;\mathbb{E}_{(x,y)}\Bigl[ \max_{\|\delta\| \leq \varepsilon} \mathcal{L}\bigl(f(x+\delta; \theta), y\bigr) \Bigr].
\]

- Inner max: worst-case perturbation (e.g. PGD). Outer min: train \( \theta \) so the model is robust to that perturbation.
- **Implementation:** Mix clean loss and adversarial loss: \( (1-\lambda)\mathcal{L}(x,y) + \lambda \mathcal{L}(x_{\text{adv}}, y) \), with \( x_{\text{adv}} \) from PGD on the **true** label \( y \).

### 5.8 Gradient regularization (defense)

\[
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(x, y) + \lambda \bigl\| \nabla_x \mathcal{L}(x, y) \bigr\|.
\]

- Penalizes **large input gradients**, smoothing the model so small perturbations change the output less.
- \( \|\nabla_x \mathcal{L}\| \) is computed per batch (e.g. mean over samples of \( \|x.grad\| \)).

### 5.9 Adversarial detector

- **Inputs to detector:** For each sample, compute \( \bigl(f(x), \|\nabla_x \mathcal{L}\|_2 \bigr) \) (2-D feature vector).
- **Labels:** 0 = clean, 1 = adversarial (generated by FGSM/PGD).
- **Model:** Random Forest (or similar) on standardized 2-D features; output = P(adversarial).
- **Training:** Pairs \( (X_{\text{clean}}, X_{\text{adv}}) \); no gradient through the fraud model for the detector training (only feature extraction uses gradients).

---

## 6. Data Processing (Detailed)

### 6.1 Sources

- **Synthetic:** \( N \) samples, \( D \) features, imbalanced (e.g. 0.2% fraud); two Gaussians (different mean/scale) for fraud vs legit; reproducible with `random_state`.
- **OpenML:** e.g. **42477** (Default of Credit Card Clients: 30k samples, 24 columns, target `y`); or **42175** (Credit Card Fraud). Target is mapped to **Class** ∈ {0, 1}; non-numeric columns dropped or coerced; rows with NaNs dropped.
- **CSV:** User file with a **Class** (or `class`) column; same train/val/split and scaling logic.

### 6.2 Splitting and scaling

- **Stratified** 80/20 train/val on \( (X, y) \).
- **StandardScaler** fit on \( X_{\text{train}} \) only; transform both \( X_{\text{train}} \) and \( X_{\text{val}} \).
- **Feature bounds:** \( x_{\min} = \min(X_{\text{train}}, \text{axis}=0) \), \( x_{\max} = \max(X_{\text{train}}, \text{axis}=0) \). Used for projection; optionally expanded for attack (see 5.6).

### 6.3 Balancing (training set only)

- **Undersample:** Keep all frauds; randomly sample legitimates so \( n_{\text{legit}} \leq \text{balance\_ratio} \times n_{\text{fraud}} \).
- **SMOTE:** Undersample then SMOTE (imbalanced-learn) to balance classes (with a cap on majority size).
- **Class weight:** No resampling; set BCE `pos_weight = n_neg / n_pos` (capped) so the loss up-weights fraud.
- Validation set is **never** resampled (realistic evaluation).

---

## 7. Baseline Model (MLP)

- **Architecture:** Input dim \( D \) → Linear(\( D \), 64) → ReLU → Dropout(0.2) → Linear(64, 32) → ReLU → Dropout(0.2) → Linear(32, 1) → Sigmoid. Output = P(fraud).
- **Loss:** BCE; optionally with `pos_weight` when using class-weight balancing.
- **Training:** Adam, default lr \( 10^{-3} \); batch size 256; multiple epochs; validation accuracy logged.
- **Inference:** `predict_proba(x)` returns P(fraud); decision threshold 0.5 for binary prediction.

---

## 8. Attack Implementation (Step-by-Step)

1. **Select** fraudulent samples (e.g. \( y = 1 \) on validation, or only those also **predicted** as fraud by the model for ASR).
2. **Compute** \( g = \nabla_x \mathcal{L}(x, 0) \) (evasion target 0).
3. **Perturb:** FGSM: \( x + \delta \) with \( \delta = -\varepsilon \operatorname{sign}(g) \); PGD: iterative update with step size \( \alpha \) and L∞ clip on \( \delta \).
4. **Project** to \([x_{\min}, x_{\max}]\) (and optional expanded bounds in experiments).
5. **Re-evaluate** \( f(x_{\text{adv}}) \); compare to \( f(x) \).
6. **Measure** ASR, evasion rate, recall, L2/L∞ norms, probability reduction (see Section 9).

---

## 9. Evaluation Metrics (with formulae)

- **Fraud recall (after attack):** Among true frauds, fraction predicted as fraud:
  \[
  \text{Recall} = \frac{|\{i : y_i=1 \wedge \hat{y}_i^{\text{adv}}=1\}|}{|\{i : y_i=1\}|}.
  \]
- **Attack Success Rate (ASR):** Among samples that are **true fraud** and **predicted fraud on clean input**, fraction that become **predicted legit after attack**:
  \[
  \text{ASR} = \frac{|\{i : y_i=1,\, \hat{y}_i^{\text{clean}}=1,\, \hat{y}_i^{\text{adv}}=0\}|}{|\{i : y_i=1,\, \hat{y}_i^{\text{clean}}=1\}|}.
  \]
  If denominator is 0, ASR = 0.
- **Evasion rate:** Among **all** true frauds, fraction predicted legit after attack:
  \[
  \text{Evasion} = \frac{|\{i : y_i=1 \wedge \hat{y}_i^{\text{adv}}=0\}|}{|\{i : y_i=1\}|}.
  \]
- **Perturbation L2 (mean over samples):** \( \frac{1}{n}\sum_i \|x_{\text{adv}}^{(i)} - x^{(i)}\|_2 \).
- **Perturbation L∞ (mean over samples):** \( \frac{1}{n}\sum_i \|x_{\text{adv}}^{(i)} - x^{(i)}\|_\infty \).
- **Probability reduction:** \( \frac{1}{n}\sum_i \bigl( f(x^{(i)}) - f(x_{\text{adv}}^{(i)}) \bigr) \).

---

## 10. Defenses (Short Method Summaries)

1. **Adversarial training:** For each batch, generate PGD adversarial examples (with true labels), then minimize a convex combination of clean BCE and adversarial BCE. Model sees both clean and adversarial inputs; default \( \varepsilon_{\text{adv}} = 0.2 \), PGD steps 7, \( \alpha = \varepsilon/2 \).
2. **Gradient regularization:** Add \( \lambda \|\nabla_x \mathcal{L}\| \) (e.g. mean over batch) to the BCE loss; \( \lambda \) (e.g. 0.05) controls strength. Reduces sensitivity to input perturbations.
3. **Adversarial detector:** Binary classifier (Random Forest) on features \( \bigl(f(x), \|\nabla_x \mathcal{L}\|_2\bigr) \); trained on clean vs PGD-generated adversarial samples; at test time outputs P(adversarial). Can be used to flag or reject suspicious inputs.

---

## 11. Experimental Framework

- **Epsilon sweep:** e.g. \( \varepsilon \in [0.01, 0.05, 0.1, \ldots, 0.5] \) (15 values).
- **Comparisons:** FGSM vs PGD; baseline vs adversarial vs gradreg models.
- **Black-box extensions:** Source-to-target transfer matrices across the trained models, plus a shadow-model attack where a lightweight substitute is trained from a subset of the data and its adversarial examples are evaluated on the target model.
- **Outputs:** Curves of **ASR vs ε**, **Evasion rate vs ε**, **Recall vs ε**, **Probability reduction vs ε** (per model and per attack method), plus transfer heatmaps and shadow-model comparison tables. Optional expanded bounds (e.g. 20%) so evasion rate can increase with ε without over-clipping.

---

## 12. Dashboard (Streamlit + Plotly)

- **Sidebar:** Defense model (baseline / adversarial / gradreg), "Use adversarial detector", ε slider, FGSM vs PGD, PGD steps, **sample selector** (only true frauds that the model predicts as fraud, for single attack).
- **Main:** Current P(fraud) for selected sample; **Run single attack** → before/after P(fraud), ΔP(fraud), L2/L∞, detector score, before/after bar chart, feature-delta table; **Run full experiment** → tabs: ASR vs ε, Evasion rate vs ε, Recall vs ε, Probability reduction vs ε (all models × FGSM/PGD); **Transfer / black-box analysis** → source-to-target heatmap and transfer table; **Shadow-model analysis** → substitute model training, transfer metrics, and feature-change summary. Professional, formal styling with a cleaner grouped layout.

---

## 13. Project Layout and Scripts

- **`data/load_data.py`:** `load_fraud_data(..., data_path, openml_id, balance_method, balance_ratio)`, `get_dataloaders`, `_load_openml_fraud`, `_balance_train`.
- **`src/model.py`:** `FraudMLP`, `train_epoch`, `evaluate`.
- **`src/attacks.py`:** `compute_input_gradient`, `fgsm`, `pgd` (evasion target \( y=0 \) in gradient).
- **`src/constraints.py`:** `project_to_bounds`, `project_perturbation`.
- **`src/metrics.py`:** `fraud_recall`, `attack_success_rate`, `evasion_rate`, `perturbation_norms`, `probability_reduction`.
- **`src/experiment.py`:** `load_model`, `run_experiment` (epsilons, expand_bounds_fraction), `run_transfer_matrix` for source-to-target attack transfer.
- **`src/detector.py`:** `extract_detector_features`, `train_detector`, `predict_detector`, `save_detector`, `load_detector`.
- **`src/train.py`:** `train_baseline`, `train_adversarial`, `train_gradreg` (with OpenML, balance_method, class_weight).
- **`app.py`:** Streamlit app; uses `CREDIT_CARD_FRAUD_OPENML_ID`, same `load_fraud_data` as training, and now includes cleaner UI sections, transfer attack analysis, and shadow-model black-box attacks.
- **`scripts/train_all.py`:** Trains baseline, adversarial, gradreg; saves to `artifacts/`.
- **`scripts/check_fraud_predictions.py`:** Reports dataset and validation counts; per-model predicted fraud/legit on validation.
- **`tests/test_e2e.py`:** OpenML load → train baseline (2 epochs) → FGSM/PGD → experiment → detector train/save/load; uses `SCIKIT_LEARN_DATA` in project for OpenML cache.

---

## 14. Important Implementation Nuances

- **Evasion target:** Attacks use **\( y_{\text{target}} = 0 \)** in the gradient (code: `y_attack = zeros`), so the gradient minimizes P(fraud). The project PDF's "\( y \)" in \( \nabla_x L(x,y) \) is this target, not the true label, for evasion.
- **Expanded bounds:** For large ε, strict training bounds can clip the perturbation back and make P(fraud) rise. The experiment and dashboard use **expanded bounds** (e.g. 20% of span) so evasion rate vs ε behaves as expected.
- **ASR vs evasion:** ASR only counts frauds that were **detected** on clean input; evasion rate counts **all** frauds predicted legit after attack. Both are reported in the dashboard.
- **Detector features:** Exactly \( \bigl(f(x), \|\nabla_x \mathcal{L}(x,y)\|_2\bigr) \); for clean, \( y \) is model prediction; for adversarial, \( y=1 \) (fraud) when generating the gradient for the perturbed sample.
- **Checkpoints:** Each model saves `model_state`, `input_dim`, `feature_bounds`, `feature_names`; detector saves Random Forest + scaler via joblib.

---

## 15. Future Scope (from PDF)

Black-box attacks, transferability, shadow-model attacks, certified robustness, randomized smoothing, real-time API, extension to intrusion detection.

---

## 16. Deliverables Checklist

- [ ] Fully working dashboard (Streamlit + Plotly).
- [ ] Research-style report (using this reference + project PDF structure).
- [ ] Experimental dataset (OpenML 42477 / 42175 or synthetic).
- [ ] Source code repository (data, src, app, scripts, tests).
- [ ] (Optional) Demonstration video.

---

*End of report reference. Use this together with the project PDF structure (numbered sections 1–13) to write the full report; every formula and method listed here should appear in the report where relevant.*
