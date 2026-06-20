import math
from collections import defaultdict

import numpy as np
import torch


def dice_per_sample(logits, target, threshold=0.5, eps=1e-6):
    probs = torch.sigmoid(logits)
    pred = (probs >= threshold).float()
    target = target.float()
    reduce_dims = tuple(range(1, pred.ndim))
    intersection = (pred * target).sum(dim=reduce_dims)
    denominator = pred.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    return ((2.0 * intersection + eps) / (denominator + eps)).detach().cpu().numpy()


def wasserstein_1d(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    values = np.sort(np.concatenate([x, y]))
    if len(values) <= 1:
        return 0.0
    deltas = np.diff(values)
    x_cdf = np.searchsorted(np.sort(x), values[:-1], side="right") / len(x)
    y_cdf = np.searchsorted(np.sort(y), values[:-1], side="right") / len(y)
    return float(np.sum(np.abs(x_cdf - y_cdf) * deltas))


def normalized_lpe(scores_a, scores_b, support=(0.0, 1.0)):
    distance = wasserstein_1d(scores_a, scores_b)
    if math.isnan(distance):
        return float("nan")
    span = max(float(support[1] - support[0]), 1e-8)
    return distance / span


def _pearsonr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 1.0
    r = float(np.corrcoef(x, y)[0, 1])
    # Normal approximation fallback; avoids adding scipy as a hard dependency.
    z = abs(r) * math.sqrt(max(len(x) - 3, 1))
    p = math.erfc(z / math.sqrt(2.0))
    return r, p


def fairness_report(scores, sensitive, attr_names, support=(0.0, 1.0), eps=1e-3):
    scores = np.asarray(scores, dtype=np.float64)
    sensitive = np.asarray(sensitive)
    report = {
        "overall_dice": float(np.mean(scores)) if len(scores) else float("nan"),
        "attributes": {},
        "gpe": float("nan"),
    }
    weighted_lpes = []
    weights = []

    for attr_idx, attr_name in enumerate(attr_names):
        groups = defaultdict(list)
        attr_values = sensitive[:, attr_idx]
        for value, score in zip(attr_values, scores):
            groups[int(value)].append(float(score))

        group_means = {
            str(group): float(np.mean(group_scores))
            for group, group_scores in sorted(groups.items())
        }

        pair_lpes = {}
        group_ids = sorted(groups)
        for i, left in enumerate(group_ids):
            for right in group_ids[i + 1 :]:
                key = f"{left}_vs_{right}"
                pair_lpes[key] = normalized_lpe(groups[left], groups[right], support)

        valid_lpes = [v for v in pair_lpes.values() if not math.isnan(v)]
        attr_lpe = float(np.mean(valid_lpes)) if valid_lpes else float("nan")

        encoded_attr = attr_values.astype(np.float64)
        rho, p_value = _pearsonr(encoded_attr, scores)
        weight = abs(rho) * (1.0 - p_value) + eps
        if not math.isnan(attr_lpe):
            weighted_lpes.append(attr_lpe)
            weights.append(weight)

        report["attributes"][attr_name] = {
            "group_dice": group_means,
            "pair_lpe": pair_lpes,
            "lpe": attr_lpe,
            "rho": rho,
            "p_value": p_value,
            "gpe_weight": weight,
        }

    if weighted_lpes:
        weights = np.asarray(weights, dtype=np.float64)
        weighted_lpes = np.asarray(weighted_lpes, dtype=np.float64)
        report["gpe"] = float(np.sum(weights * weighted_lpes) / np.sum(weights))

    return report

