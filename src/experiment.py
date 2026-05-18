"""
Experiment runner: sweep epsilon, compare FGSM vs PGD, with/without defenses.
Produces ASR vs epsilon, Recall vs epsilon, and defense recovery.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.load_data import load_fraud_data
from src.model import FraudMLP
from src.attacks import fgsm, pgd
from src.metrics import fraud_recall, attack_success_rate, evasion_rate, perturbation_norms, probability_reduction, mean_post_attack_prob


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = FraudMLP(ckpt["input_dim"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt["feature_bounds"], ckpt.get("feature_names", [])


def run_experiment(
    model,
    X_val,
    y_val,
    feature_bounds,
    device,
    epsilons=(0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5),
    attack_method="fgsm",
    pgd_steps=10,
    expand_bounds_fraction=0.2,
):
    """
    For each epsilon: compute ASR, recall after attack, L2/Linf norms, prob reduction.
    Only consider fraud samples (y==1) for ASR.

    expand_bounds_fraction: expand feature bounds by this fraction of (max-min) on each side
    so that at large epsilon the attack is not clamped back into the fraud region (which
    would make P(fraud) rise and evasion rate fall with epsilon).
    """
    feature_min, feature_max = np.asarray(feature_bounds[0]), np.asarray(feature_bounds[1])
    if expand_bounds_fraction > 0:
        span = feature_max - feature_min
        span = np.where(span < 1e-8, 1.0, span)
        margin = expand_bounds_fraction * span
        attack_min = feature_min - margin
        attack_max = feature_max + margin
    else:
        attack_min, attack_max = feature_min, feature_max
    fraud_idx = y_val == 1
    X_fraud = X_val[fraud_idx]
    y_fraud = y_val[fraud_idx]
    if X_fraud.shape[0] == 0:
        return {"epsilons": list(epsilons), "asr": [], "recall": [], "evasion": [], "l2": [], "linf": [], "prob_red": []}

    results = {"epsilons": [], "asr": [], "recall": [], "evasion": [], "l2": [], "linf": [], "prob_red": [], "prob_after": []}
    for eps in epsilons:
        if attack_method.lower() == "fgsm":
            x_adv = fgsm(model, X_fraud, y_fraud, eps, attack_min, attack_max, device)
        else:
            x_adv = pgd(
                model, X_fraud, y_fraud, epsilon=eps, steps=pgd_steps, step_size=eps / 2,
                feature_min=attack_min, feature_max=attack_max, device=device,
            )
        prob_clean = model.predict_proba(X_fraud)
        prob_adv = model.predict_proba(x_adv)
        pred_clean = (prob_clean >= 0.5).astype(np.int64)
        pred_adv = (prob_adv >= 0.5).astype(np.int64)
        asr = attack_success_rate(y_fraud, pred_clean, pred_adv)
        evas = evasion_rate(y_fraud, pred_adv)
        recall = fraud_recall(y_fraud, pred_adv)
        l2 = perturbation_norms(X_fraud, x_adv, ord=2)
        linf = perturbation_norms(X_fraud, x_adv, ord=np.inf)
        prob_red = probability_reduction(prob_clean, prob_adv)
        prob_aft = mean_post_attack_prob(prob_adv)
        results["epsilons"].append(eps)
        results["asr"].append(asr)
        results["recall"].append(recall)
        results["evasion"].append(evas)
        results["l2"].append(l2)
        results["linf"].append(linf)
        results["prob_red"].append(prob_red)
        results["prob_after"].append(prob_aft)
    return results


def run_transfer_matrix(
    models,
    X_val,
    y_val,
    feature_bounds,
    device,
    epsilon=0.1,
    attack_method="fgsm",
    pgd_steps=10,
    expand_bounds_fraction=0.2,
):
    """
    Evaluate transferability / black-box attack success across all source-target model pairs.

    For each source model, adversarial examples are generated on that source and then
    evaluated on every target model. Returns per-metric matrices indexed by source and target.
    """
    feature_min, feature_max = np.asarray(feature_bounds[0]), np.asarray(feature_bounds[1])
    if expand_bounds_fraction > 0:
        span = feature_max - feature_min
        span = np.where(span < 1e-8, 1.0, span)
        margin = expand_bounds_fraction * span
        attack_min = feature_min - margin
        attack_max = feature_max + margin
    else:
        attack_min, attack_max = feature_min, feature_max

    fraud_idx = y_val == 1
    X_fraud = X_val[fraud_idx]
    y_fraud = y_val[fraud_idx]
    source_names = list(models.keys())
    target_names = list(models.keys())
    empty = {
        "sources": source_names,
        "targets": target_names,
        "asr": {},
        "evasion": {},
        "recall": {},
        "l2": {},
        "linf": {},
        "prob_red": {},
        "prob_after": {},
    }
    if X_fraud.shape[0] == 0:
        return empty

    clean_cache = {}
    for target_name, (target_model, _, _) in models.items():
        prob_clean = target_model.predict_proba(X_fraud)
        pred_clean = (prob_clean >= 0.5).astype(np.int64)
        clean_cache[target_name] = (prob_clean, pred_clean)

    results = {
        "sources": source_names,
        "targets": target_names,
        "asr": {source_name: {} for source_name in source_names},
        "evasion": {source_name: {} for source_name in source_names},
        "recall": {source_name: {} for source_name in source_names},
        "l2": {source_name: {} for source_name in source_names},
        "linf": {source_name: {} for source_name in source_names},
        "prob_red": {source_name: {} for source_name in source_names},
        "prob_after": {source_name: {} for source_name in source_names},
    }

    for source_name, (source_model, _, _) in models.items():
        if attack_method.lower() == "fgsm":
            x_adv = fgsm(source_model, X_fraud, y_fraud, epsilon, attack_min, attack_max, device)
        else:
            x_adv = pgd(
                source_model,
                X_fraud,
                y_fraud,
                epsilon=epsilon,
                steps=pgd_steps,
                step_size=epsilon / 2,
                feature_min=attack_min,
                feature_max=attack_max,
                device=device,
            )

        l2 = perturbation_norms(X_fraud, x_adv, ord=2)
        linf = perturbation_norms(X_fraud, x_adv, ord=np.inf)

        for target_name, (target_model, _, _) in models.items():
            prob_clean, pred_clean = clean_cache[target_name]
            prob_adv = target_model.predict_proba(x_adv)
            pred_adv = (prob_adv >= 0.5).astype(np.int64)

            results["asr"][source_name][target_name] = attack_success_rate(y_fraud, pred_clean, pred_adv)
            results["evasion"][source_name][target_name] = evasion_rate(y_fraud, pred_adv)
            results["recall"][source_name][target_name] = fraud_recall(y_fraud, pred_adv)
            results["l2"][source_name][target_name] = l2
            results["linf"][source_name][target_name] = linf
            results["prob_red"][source_name][target_name] = probability_reduction(prob_clean, prob_adv)
            results["prob_after"][source_name][target_name] = mean_post_attack_prob(prob_adv)

    return results
