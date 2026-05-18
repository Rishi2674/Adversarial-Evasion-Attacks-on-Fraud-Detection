"""
Interactive dashboard for White-Box Adversarial Evasion on Fraud Detection.
Streamlit + Plotly; professional, formal styling.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data.load_data import load_fraud_data, CREDIT_CARD_FRAUD_OPENML_ID, get_dataloaders
from src.metrics import attack_success_rate, evasion_rate, fraud_recall, perturbation_norms

TORCH_IMPORT_ERROR = None
TORCH_AVAILABLE = False
torch = None
FraudMLP = None
fgsm = pgd = None
load_model = run_experiment = None
train_detector = predict_detector = save_detector = load_detector = None

try:
    import torch

    from src.model import FraudMLP
    from src.model import train_epoch, evaluate
    from src.attacks import fgsm, pgd
    from src.experiment import load_model, run_experiment
    from src.experiment import run_transfer_matrix
    from src.detector import (
        train_detector,
        predict_detector,
        save_detector,
        load_detector,
    )

    TORCH_AVAILABLE = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except Exception as exc:  # pragma: no cover - Windows DLL/environment dependent
    TORCH_IMPORT_ERROR = exc

ARTIFACTS = ROOT / "artifacts"

st.set_page_config(
    page_title="Fraud Detection — Adversarial Robustness",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for professional, formal look
st.markdown("""
<style>
    .main-header { font-family: 'Georgia', serif; font-size: 1.8rem; color: #2c3e50; margin-bottom: 0.5rem; }
    .sub-header { font-size: 0.95rem; color: #5d6d7e; margin-bottom: 1.5rem; }
    .metric-card { background: #f8f9fa; padding: 1rem; border-radius: 6px; border-left: 4px solid #3498db; margin: 0.5rem 0; }
    .stButton>button { width: 100%; border-radius: 4px; }
    div[data-testid="stSidebar"] { background: #fafafa; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_data_and_models():
    """Load dataset and all available model checkpoints."""
    X_train, X_val, y_train, y_val, feature_names, feature_bounds, scaler, _ = load_fraud_data(
        use_synthetic=False, data_path="openml", openml_id=CREDIT_CARD_FRAUD_OPENML_ID,
        balance_method=None, balance_ratio=5.0,
    )
    models = {}
    for name, fname in [
        ("baseline", "fraud_mlp_baseline.pt"),
        ("adversarial", "fraud_mlp_adversarial.pt"),
        ("gradreg", "fraud_mlp_gradreg.pt"),
    ]:
        path = ARTIFACTS / fname
        if path.exists():
            models[name] = load_model(str(path), DEVICE)
    if not models:
        st.warning("No model checkpoints found. Run training first (see README).")
        return None, None, None, None, None, None, None
    return X_train, X_val, y_train, y_val, feature_names, feature_bounds, models


def get_fraud_indices(y_val):
    return np.where(y_val == 1)[0]


def get_fraud_detected_indices(model, X_val, y_val, device):
    """Indices where sample is true fraud (y=1) AND model predicts fraud (P >= 0.5)."""
    fraud_idx = get_fraud_indices(y_val)
    if len(fraud_idx) == 0:
        return np.array([], dtype=np.int64)
    X_fraud = X_val[fraud_idx]
    prob = model.predict_proba(X_fraud)
    detected = np.atleast_1d((prob >= 0.5).squeeze()).astype(bool)
    return fraud_idx[detected]


@st.cache_resource
def train_shadow_model(sample_fraction=0.35, epochs=8, hidden_dims=(32, 16)):
    """Train a lightweight shadow model on a subset of the training data for black-box transfer attacks."""
    X_train, X_val, y_train, y_val, feature_names, feature_bounds, scaler, _ = load_fraud_data(
        use_synthetic=False,
        data_path="openml",
        openml_id=CREDIT_CARD_FRAUD_OPENML_ID,
        balance_method="undersample",
        balance_ratio=5.0,
    )
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_train), size=max(64, int(len(X_train) * sample_fraction)), replace=False)
    X_shadow = X_train[idx]
    y_shadow = y_train[idx]
    train_loader, val_loader = get_dataloaders(X_shadow, y_shadow, X_val, y_val, batch_size=256)
    shadow = FraudMLP(X_train.shape[1], hidden_dims=hidden_dims).to(DEVICE)
    optimizer = torch.optim.Adam(shadow.parameters(), lr=1e-3)
    criterion = torch.nn.BCELoss()
    progress = st.progress(0)
    status = st.empty()
    for epoch in range(epochs):
        status.text(f"Training shadow model: epoch {epoch + 1}/{epochs}")
        train_epoch(shadow, train_loader, optimizer, criterion, DEVICE)
        progress.progress((epoch + 1) / epochs)
    progress.empty()
    status.empty()
    shadow.eval()
    val_acc = evaluate(shadow, val_loader, DEVICE)
    return shadow, feature_bounds, feature_names, float(val_acc)


def main():
    st.markdown(
        "<div class='main-header'>Adversarial Evasion and Transfer Attacks on Fraud Detection</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='sub-header'>White-box attacks, transfer/black-box evaluation, and defense comparison in one dashboard.</div>",
        unsafe_allow_html=True,
    )

    if not TORCH_AVAILABLE:
        st.error("PyTorch could not be loaded in this Windows environment, so the demo cannot start.")
        st.code(f"{TORCH_IMPORT_ERROR.__class__.__name__}: {TORCH_IMPORT_ERROR}")
        st.info(
            "If you need the full app, reinstall PyTorch in this virtual environment or use a CPU-only build. "
            "On Windows, this error is often caused by a missing Microsoft Visual C++ runtime or an incompatible torch wheel."
        )
        return

    data = load_data_and_models()
    if data[0] is None:
        st.info("To get started: run `python src/train.py --mode baseline --epochs 20` then restart this app.")
        return

    X_train, X_val, y_train, y_val, feature_names, feature_bounds, models = data
    feature_min, feature_max = feature_bounds
    fraud_indices = get_fraud_indices(y_val)
    if len(fraud_indices) == 0:
        st.warning("No fraud samples in validation set. Using first 10 samples for demo (evasion attack still targets reducing P(fraud)).")
        fraud_indices = np.arange(min(10, len(y_val)))

    # Expanded bounds for attack (same as full experiment) so single-attack direction is correct at large ε
    expand = 0.2
    span = np.asarray(feature_max) - np.asarray(feature_min)
    span = np.where(span < 1e-8, 1.0, span)
    attack_min = np.asarray(feature_min) - expand * span
    attack_max = np.asarray(feature_max) + expand * span

    st.sidebar.header("Quick Controls")
    model_choice = st.sidebar.selectbox(
        "Defense model",
        list(models.keys()),
        format_func=lambda x: x.capitalize(),
    )
    use_detector = st.sidebar.checkbox("Use adversarial detector", value=False)
    epsilon = st.sidebar.slider("Attack strength (ε)", 0.01, 0.5, 0.1, 0.01)
    attack_method = st.sidebar.radio("Attack method", ["FGSM", "PGD"], horizontal=True)
    pgd_steps = st.sidebar.number_input("PGD steps", min_value=1, max_value=20, value=10) if attack_method == "PGD" else 5

    with st.sidebar.expander("Display hints", expanded=False):
        st.write("Use the main attack button for a single sample.")
        st.write("Use the experiment section for epsilon sweeps.")
        st.write("Use the transfer section for black-box-style evaluation.")

    model, _, _ = models[model_choice]
    # Only show fraud samples that this model predicted as fraud (true positives)
    fraud_detected_indices = get_fraud_detected_indices(model, X_val, y_val, DEVICE)
    detector_obj, detector_scaler = None, None
    if use_detector:
        det_path = ARTIFACTS / "adversarial_detector.joblib"
        if det_path.exists():
            detector_obj, detector_scaler = load_detector(str(det_path))
        else:
            with st.spinner("Training adversarial detector (one-time)..."):
                X_fraud = X_val[fraud_indices]
                y_fraud = y_val[fraud_indices]
                base_model = models.get("baseline", list(models.values())[0])[0]
                x_adv = pgd(
                    base_model, X_fraud, y_fraud, epsilon=0.2, steps=5, step_size=0.1,
                    feature_min=feature_min, feature_max=feature_max, device=DEVICE,
                )
                detector_obj, detector_scaler = train_detector(base_model, X_fraud[:500], x_adv[:500], DEVICE)
                save_detector(detector_obj, detector_scaler, str(det_path))
            st.sidebar.success("Detector trained and saved.")

    # Sample selection: only true frauds that this model predicted as fraud
    if len(fraud_detected_indices) == 0:
        st.sidebar.info(
            "No validation samples are both **true fraud** and **predicted as fraud** by this model. "
            "Run single attack is disabled for this model."
        )
        sample_idx = 0
        idx = fraud_indices[0] if len(fraud_indices) > 0 else 0
    else:
        sample_idx = st.sidebar.selectbox(
            "Fraud sample (true fraud, predicted as fraud)",
            range(len(fraud_detected_indices)),
            format_func=lambda i: f"Sample index {fraud_detected_indices[i]}",
        )
        idx = fraud_detected_indices[sample_idx]
        st.sidebar.caption(f"Showing {len(fraud_detected_indices)} of {len(fraud_indices)} true frauds (detected by this model).")
    x_clean = X_val[idx : idx + 1]
    y_clean = y_val[idx]

    st.divider()
    action_col1, action_col2 = st.columns(2)
    with action_col1:
        run_single_enabled = len(fraud_detected_indices) > 0
        if st.button("Run single attack", disabled=not run_single_enabled, use_container_width=True):
            st.session_state["run_single"] = True
    with action_col2:
        if st.button("Run full experiment", use_container_width=True):
            st.session_state["run_experiment"] = True

    # Current model output (live probability for selected sample)
    st.subheader("Current model output")
    prob_now = model.predict_proba(x_clean)[0]
    pred_now = "Fraud" if prob_now >= 0.5 else "Legitimate"
    metrics_col1, metrics_col2 = st.columns([1, 2])
    with metrics_col1:
        st.metric("P(fraud)", f"{prob_now:.4f}")
        st.caption(f"Prediction: **{pred_now}**")
    with metrics_col2:
        st.caption("Selected sample details")
        sample_summary = pd.DataFrame(
            {
                "Field": ["Validation index", "True label", "Model choice"],
                "Value": [int(idx), int(y_clean), model_choice.capitalize()],
            }
        )
        st.dataframe(sample_summary, use_container_width=True, hide_index=True)

    # Single attack section — evasion: always target reducing P(fraud), so use y_true=1 for gradient
    if st.session_state.get("run_single"):
        st.subheader("Single attack result")
        st.caption("Evasion attack: perturbation is chosen to **reduce** P(fraud). P(fraud) after should be ≤ before.")
        evasion_target = np.array([1])  # Evasion: attacker has fraud sample, wants model to output legit
        x_adv = (
            pgd(
                model, x_clean, evasion_target, epsilon=epsilon, steps=pgd_steps, step_size=epsilon / 2,
                feature_min=attack_min, feature_max=attack_max, device=DEVICE,
            )
            if attack_method == "PGD"
            else fgsm(model, x_clean, evasion_target, epsilon, attack_min, attack_max, DEVICE)
        )
        prob_before = model.predict_proba(x_clean)[0]
        prob_after = model.predict_proba(x_adv)[0]
        delta = x_adv - x_clean
        l2 = float(np.linalg.norm(delta))
        linf = float(np.abs(delta).max())

        attack_metrics = st.columns(5)
        attack_metrics[0].metric("P(fraud) before", f"{prob_before:.3f}")
        attack_metrics[1].metric("P(fraud) after", f"{prob_after:.3f}")
        attack_metrics[2].metric("Delta P(fraud)", f"{prob_after - prob_before:.4f}")
        attack_metrics[3].metric("L2 norm", f"{l2:.4f}")
        attack_metrics[4].metric("L∞ norm", f"{linf:.4f}")

        if detector_obj is not None:
            adv_score = predict_detector(detector_obj, detector_scaler, model, x_adv, DEVICE)[0]
            st.metric("Detector P(adversarial)", f"{adv_score:.3f}")

        fig_bar = go.Figure(
            data=[
                go.Bar(name="Before", x=["Fraud probability"], y=[prob_before], marker_color="#3498db"),
                go.Bar(name="After", x=["Fraud probability"], y=[prob_after], marker_color="#e74c3c"),
            ]
        )
        fig_bar.update_layout(
            title="Before vs after attack",
            yaxis_title="Probability",
            yaxis_range=[0, 1],
            barmode="group",
            template="plotly_white",
            font=dict(size=12),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        st.caption("Feature change (delta)")
        delta_df = np.round(delta[0], 5)
        st.dataframe(
            {feature_names[i]: [delta_df[i]] for i in range(min(10, len(feature_names)))},
            use_container_width=True,
            hide_index=True,
        )
        if len(feature_names) > 10:
            st.caption(f"… and {len(feature_names) - 10} more features.")

    st.divider()

    # Full experiment section
    if st.session_state.get("run_experiment"):
        st.subheader("Full experiment: ASR and Recall vs ε")
        epsilons = np.round(np.linspace(0.01, 0.5, 15), 3).tolist()
        progress = st.progress(0)
        all_results = {}
        for i, (name, (m, fb, _)) in enumerate(models.items()):
            progress.progress((i + 1) / len(models))
            res_fgsm = run_experiment(m, X_val, y_val, fb, DEVICE, epsilons=epsilons, attack_method="fgsm")
            res_pgd = run_experiment(m, X_val, y_val, fb, DEVICE, epsilons=epsilons, attack_method="pgd", pgd_steps=10)
            all_results[name] = {"fgsm": res_fgsm, "pgd": res_pgd}
        progress.empty()

        tab1, tab2, tab3 = st.tabs(["ASR vs ε", "Evasion rate vs ε", "Recall vs ε"])
        with tab1:
            st.caption(
                "**ASR** = among frauds that were *detected as fraud on clean input*, the fraction evaded (predicted legit after attack). "
                "ASR is 0 when no fraud is detected on clean data for that model."
            )
            fig_asr = go.Figure()
            for name, res_dict in all_results.items():
                for meth, res in res_dict.items():
                    fig_asr.add_trace(
                        go.Scatter(
                            x=res["epsilons"],
                            y=res["asr"],
                            mode="lines+markers",
                            name=f"{name} ({meth.upper()})",
                        )
                    )
            fig_asr.update_layout(
                title="Attack Success Rate vs ε",
                xaxis_title="ε",
                yaxis_title="ASR",
                template="plotly_white",
                legend=dict(orientation="h"),
                font=dict(size=11),
            )
            st.plotly_chart(fig_asr, use_container_width=True)
        with tab2:
            st.caption(
                "**Evasion rate** = fraction of *all* fraud samples predicted as legit after attack. "
                "A successful attack *decreases* P(fraud), so evasion rate should **increase** with ε. "
                "Feature bounds are expanded (20%) so large-ε steps are not clamped back into the fraud region."
            )
            fig_evas = go.Figure()
            for name, res_dict in all_results.items():
                for meth, res in res_dict.items():
                    evas = res.get("evasion", [])
                    if not evas:
                        continue
                    fig_evas.add_trace(
                        go.Scatter(
                            x=res["epsilons"],
                            y=evas,
                            mode="lines+markers",
                            name=f"{name} ({meth.upper()})",
                        )
                    )
            fig_evas.update_layout(
                title="Evasion rate vs ε",
                xaxis_title="ε",
                yaxis_title="Evasion rate",
                yaxis_range=[0, 1],
                template="plotly_white",
                legend=dict(orientation="h"),
                font=dict(size=11),
            )
            st.plotly_chart(fig_evas, use_container_width=True)
        with tab3:
            fig_rec = go.Figure()
            for name, res_dict in all_results.items():
                for meth, res in res_dict.items():
                    fig_rec.add_trace(
                        go.Scatter(
                            x=res["epsilons"],
                            y=res["recall"],
                            mode="lines+markers",
                            name=f"{name} ({meth.upper()})",
                        )
                    )
            fig_rec.update_layout(
                title="Fraud Recall after attack vs ε",
                xaxis_title="ε",
                yaxis_title="Recall",
                template="plotly_white",
                legend=dict(orientation="h"),
                font=dict(size=11),
            )
            st.plotly_chart(fig_rec, use_container_width=True)
        st.success("Experiment complete. Compare defense models in the charts above.")

    st.divider()

    # Transfer / shadow black-box analysis
    st.subheader("Transfer and shadow-model black-box analysis")
    st.caption(
        "Transfer attacks craft perturbations on one model and test them on another. Shadow attacks add a substitute model trained from the same data, then transfer its adversarial examples to the target."
    )

    transfer_tab, shadow_tab = st.tabs(["Transfer matrix", "Shadow model attack"])

    with transfer_tab:
        transfer_source = st.selectbox(
            "Source model used to craft attacks",
            list(models.keys()),
            format_func=lambda x: x.capitalize(),
            key="transfer_source",
        )
        transfer_attack_method = st.radio(
            "Transfer attack method",
            ["FGSM", "PGD"],
            horizontal=True,
            key="transfer_attack_method",
        )
        transfer_epsilon = st.slider("Transfer attack strength (ε)", 0.01, 0.5, 0.1, 0.01, key="transfer_epsilon")
        transfer_pgd_steps = (
            st.number_input("Transfer PGD steps", min_value=1, max_value=20, value=10, key="transfer_pgd_steps")
            if transfer_attack_method == "PGD"
            else 5
        )

        if st.button("Run transfer attack matrix"):
            st.session_state["run_transfer_matrix"] = True

        if st.session_state.get("run_transfer_matrix"):
            transfer_results = run_transfer_matrix(
                models,
                X_val,
                y_val,
                feature_bounds,
                DEVICE,
                epsilon=transfer_epsilon,
                attack_method=transfer_attack_method.lower(),
                pgd_steps=int(transfer_pgd_steps),
            )

            source_names = transfer_results["sources"]
            target_names = transfer_results["targets"]
            asr_matrix = np.array(
                [[transfer_results["asr"][src][tgt] for tgt in target_names] for src in source_names],
                dtype=float,
            )

            fig_transfer = go.Figure(
                data=go.Heatmap(
                    z=asr_matrix,
                    x=target_names,
                    y=source_names,
                    colorscale="Blues",
                    zmin=0,
                    zmax=1,
                    colorbar=dict(title="ASR"),
                )
            )
            fig_transfer.update_layout(
                title="Transfer attack success rate (source model → target model)",
                xaxis_title="Target model",
                yaxis_title="Source model",
                template="plotly_white",
                font=dict(size=11),
            )
            st.plotly_chart(fig_transfer, use_container_width=True)

            focused_source = st.selectbox(
                "Inspect source row",
                source_names,
                format_func=lambda x: x.capitalize(),
                index=source_names.index(transfer_source) if transfer_source in source_names else 0,
                key="transfer_focused_source",
            )
            transfer_df = pd.DataFrame(
                {
                    "Target": target_names,
                    "ASR": [transfer_results["asr"][focused_source][tgt] for tgt in target_names],
                    "Evasion": [transfer_results["evasion"][focused_source][tgt] for tgt in target_names],
                    "Recall": [transfer_results["recall"][focused_source][tgt] for tgt in target_names],
                    "Prob. reduction": [transfer_results["prob_red"][focused_source][tgt] for tgt in target_names],
                    "L2": [transfer_results["l2"][focused_source][tgt] for tgt in target_names],
                    "L∞": [transfer_results["linf"][focused_source][tgt] for tgt in target_names],
                }
            )
            st.dataframe(transfer_df, use_container_width=True, hide_index=True)
            st.success("Transfer matrix complete. Compare source-to-target transferability above.")

    with shadow_tab:
        st.markdown("**Shadow model setup**")
        shadow_cols = st.columns([1, 1, 1])
        with shadow_cols[0]:
            shadow_sample_fraction = st.slider("Shadow training fraction", 0.1, 0.8, 0.35, 0.05, key="shadow_sample_fraction")
        with shadow_cols[1]:
            shadow_epochs = st.number_input("Shadow training epochs", min_value=1, max_value=20, value=8, key="shadow_epochs")
        with shadow_cols[2]:
            shadow_hidden = st.selectbox("Shadow size", ["Small", "Medium"], index=0, key="shadow_hidden")

        shadow_hidden_dims = (32, 16) if shadow_hidden == "Small" else (64, 32)
        target_for_shadow = st.selectbox(
            "Target model",
            list(models.keys()),
            format_func=lambda x: x.capitalize(),
            key="shadow_target_model",
        )
        shadow_attack_method = st.radio(
            "Shadow attack method",
            ["FGSM", "PGD"],
            horizontal=True,
            key="shadow_attack_method",
        )
        shadow_epsilon = st.slider("Shadow attack strength (ε)", 0.01, 0.5, 0.1, 0.01, key="shadow_epsilon")
        shadow_pgd_steps = (
            st.number_input("Shadow PGD steps", min_value=1, max_value=20, value=10, key="shadow_pgd_steps")
            if shadow_attack_method == "PGD"
            else 5
        )

        if st.button("Train shadow model and run attack"):
            st.session_state["run_shadow_attack"] = True

        if st.session_state.get("run_shadow_attack"):
            with st.spinner("Training shadow model from the project data..."):
                shadow_model, shadow_feature_bounds, shadow_feature_names, shadow_val_acc = train_shadow_model(
                    sample_fraction=shadow_sample_fraction,
                    epochs=int(shadow_epochs),
                    hidden_dims=shadow_hidden_dims,
                )

            target_model, target_bounds, target_feature_names = models[target_for_shadow]
            X_fraud = X_val[y_val == 1]
            y_fraud = y_val[y_val == 1]
            shadow_attack_min = np.asarray(shadow_feature_bounds[0])
            shadow_attack_max = np.asarray(shadow_feature_bounds[1])
            if shadow_attack_method == "PGD":
                x_shadow_adv = pgd(
                    shadow_model,
                    X_fraud,
                    y_fraud,
                    epsilon=shadow_epsilon,
                    steps=int(shadow_pgd_steps),
                    step_size=shadow_epsilon / 2,
                    feature_min=shadow_attack_min,
                    feature_max=shadow_attack_max,
                    device=DEVICE,
                )
            else:
                x_shadow_adv = fgsm(
                    shadow_model,
                    X_fraud,
                    y_fraud,
                    shadow_epsilon,
                    shadow_attack_min,
                    shadow_attack_max,
                    DEVICE,
                )

            shadow_prob_clean = target_model.predict_proba(X_fraud)
            shadow_prob_adv = target_model.predict_proba(x_shadow_adv)
            shadow_pred_clean = (shadow_prob_clean >= 0.5).astype(np.int64)
            shadow_pred_adv = (shadow_prob_adv >= 0.5).astype(np.int64)
            shadow_asr = attack_success_rate(y_fraud, shadow_pred_clean, shadow_pred_adv)
            shadow_evasion = evasion_rate(y_fraud, shadow_pred_adv)
            shadow_recall = fraud_recall(y_fraud, shadow_pred_adv)
            shadow_delta = shadow_prob_clean - shadow_prob_adv

            shadow_summary_cols = st.columns(4)
            shadow_summary_cols[0].metric("Shadow val acc", f"{shadow_val_acc:.3f}")
            shadow_summary_cols[1].metric("Transfer ASR", f"{shadow_asr:.3f}")
            shadow_summary_cols[2].metric("Evasion rate", f"{shadow_evasion:.3f}")
            shadow_summary_cols[3].metric("Recall", f"{shadow_recall:.3f}")

            fig_shadow = go.Figure()
            fig_shadow.add_trace(go.Bar(name="Before", x=["P(fraud)"], y=[float(shadow_prob_clean.mean())], marker_color="#4C78A8"))
            fig_shadow.add_trace(go.Bar(name="After", x=["P(fraud)"], y=[float(shadow_prob_adv.mean())], marker_color="#F58518"))
            fig_shadow.update_layout(
                title="Shadow-model attack transferred to target model",
                yaxis_title="Mean probability",
                yaxis_range=[0, 1],
                barmode="group",
                template="plotly_white",
            )
            st.plotly_chart(fig_shadow, use_container_width=True)

            shadow_df = pd.DataFrame(
                {
                    "Metric": ["Mean P(fraud) before", "Mean P(fraud) after", "Mean delta", "Mean L2", "Mean L∞"],
                    "Value": [
                        float(shadow_prob_clean.mean()),
                        float(shadow_prob_adv.mean()),
                        float(shadow_delta.mean()),
                        float(perturbation_norms(X_fraud, x_shadow_adv, ord=2)),
                        float(perturbation_norms(X_fraud, x_shadow_adv, ord=np.inf)),
                    ],
                }
            )
            st.dataframe(shadow_df, use_container_width=True, hide_index=True)
            if len(shadow_feature_names) > 0:
                top_changes = np.abs((x_shadow_adv - X_fraud).mean(axis=0))
                top_idx = np.argsort(top_changes)[::-1][:8]
                st.caption("Largest average feature changes in the shadow attack")
                st.dataframe(
                    pd.DataFrame({
                        "Feature": [shadow_feature_names[i] for i in top_idx],
                        "Mean |Δ|": [float(top_changes[i]) for i in top_idx],
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
            st.success("Shadow-model black-box attack complete.")

        # with tab4:
        #     st.caption(
        #         "**Post-attack P(fraud)** = mean fraud probability after adversarial perturbation. "
        #         "Higher values mean the model is **more robust** — it still recognises fraud despite the attack. "
        #         "A robust defense keeps this curve high even at large ε."
        #     )
        #     fig_prob = go.Figure()
        #     for name, res_dict in all_results.items():
        #         for meth, res in res_dict.items():
        #             fig_prob.add_trace(
        #                 go.Scatter(
        #                     x=res["epsilons"],
        #                     y=res["prob_after"],
        #                     mode="lines+markers",
        #                     name=f"{name} ({meth.upper()})",
        #                 )
        #             )
        #     fig_prob.add_hline(y=0.5, line_dash="dash", line_color="red",
        #                       annotation_text="Decision threshold (0.5)")
        #     fig_prob.update_layout(
        #         title="Mean post-attack P(fraud) vs ε",
        #         xaxis_title="ε",
        #         yaxis_title="P(fraud) after attack",
        #         yaxis_range=[0, 1],
        #         template="plotly_white",
        #         legend=dict(orientation="h"),
        #         font=dict(size=11),
        #     )
        #     st.plotly_chart(fig_prob, use_container_width=True)

    if not st.session_state.get("run_single") and not st.session_state.get("run_experiment"):
        st.info("Use the sidebar to choose parameters, then click **Run single attack** or **Run full experiment**.")


if __name__ == "__main__":
    main()
