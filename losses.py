import torch
import torch.nn.functional as F


def dice_loss(logits, target, eps=1e-6):
    probs = torch.sigmoid(logits)
    target = target.float()
    reduce_dims = tuple(range(1, probs.ndim))
    intersection = (probs * target).sum(dim=reduce_dims)
    denominator = probs.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def segmentation_loss(logits, target, dice_weight=1.0, bce_weight=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, target.float())
    dsc = dice_loss(logits, target)
    return bce_weight * bce + dice_weight * dsc


def focal_loss(logits, target, gamma=2.0, alpha=None):
    ce = F.cross_entropy(logits, target.long(), reduction="none")
    pt = torch.exp(-ce)
    loss = (1.0 - pt).pow(gamma) * ce
    if alpha is not None:
        weight = torch.as_tensor(alpha, device=logits.device, dtype=logits.dtype)
        loss = loss * weight[target.long()]
    return loss.mean()


def multi_attribute_focal_loss(logits_list, targets, gamma=2.0):
    losses = []
    for idx, logits in enumerate(logits_list):
        losses.append(focal_loss(logits, targets[:, idx], gamma=gamma))
    return torch.stack(losses).mean()

