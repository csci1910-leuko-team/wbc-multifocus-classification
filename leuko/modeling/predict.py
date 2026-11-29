import numpy as np
from sklearn.metrics import f1_score
import torch
from torch.nn import functional as F


def macro(y, pred):
    return f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0)


def fit_temperature(logits, y):
    # One bounded scalar, chosen by development NLL. The predicted label is unchanged.
    candidates = np.geomspace(0.25, 8, 121)
    losses = [F.cross_entropy(logits / t, torch.as_tensor(y)).item() for t in candidates]
    return float(candidates[np.argmin(losses)])


def threshold_for_coverage(scores, review_fraction=0.20):
    k = int(np.ceil((1 - review_fraction) * len(scores)))
    return float(np.sort(scores)[-k])


def risk_curve(scores, correct):
    order = np.argsort(-scores, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    accepted = ends + 1
    return accepted / len(scores), np.cumsum(~correct[order])[ends] / accepted
