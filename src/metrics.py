"""
Evaluation metrics: Fraud Recall, ASR, evasion rate, L2/L_inf norms, probability reduction.
"""
import numpy as np


def fraud_recall(y_true, y_pred, fraud_label=1):
    """Recall for fraud class."""
    idx = y_true == fraud_label
    if idx.sum() == 0:
        return 0.0
    return (y_pred[idx] == fraud_label).mean()


def attack_success_rate(y_true_fraud, pred_clean, pred_adv, fraud_label=1):
    """
    Among samples that are truly fraud and predicted fraud on clean input,
    fraction that are predicted legit on adversarial input.
    Returns 0.0 when no fraud sample was predicted as fraud on clean (denominator zero).
    """
    fraud_and_detected = (y_true_fraud == fraud_label) & (pred_clean == fraud_label)
    if fraud_and_detected.sum() == 0:
        return 0.0
    pred_adv_legit = pred_adv[fraud_and_detected] != fraud_label
    return pred_adv_legit.mean()


def evasion_rate(y_true, pred_adv, fraud_label=1):
    """
    Fraction of all fraud samples predicted as non-fraud (legit) after attack.
    Unlike ASR, this does not require the sample to have been detected on clean input,
    so it is non-zero whenever the attack flips any fraud below the decision threshold.
    """
    idx = y_true == fraud_label
    if idx.sum() == 0:
        return 0.0
    return (pred_adv[idx] != fraud_label).mean()


def perturbation_norms(x_clean, x_adv, ord=2):
    """Mean L2 or L_inf norm of (x_adv - x_clean)."""
    delta = x_adv - x_clean
    if ord == 2:
        return np.linalg.norm(delta, axis=1).mean()
    return np.abs(delta).max(axis=1).mean()


def probability_reduction(prob_clean, prob_adv):
    """Mean reduction in fraud probability after attack."""
    return (prob_clean - prob_adv).mean()


def mean_post_attack_prob(prob_adv):
    """Mean fraud probability after attack. Higher = more robust model."""
    return prob_adv.mean()
