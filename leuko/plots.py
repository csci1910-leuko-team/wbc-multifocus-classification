import cv2
import numpy as np
import torch
from torch.nn import functional as F


def component(mask, reference=None):
    n, lab, stats, centers = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    if reference is None:
        center = np.array([mask.shape[1] / 2, mask.shape[0] / 2])
        score = stats[1:, cv2.CC_STAT_AREA] / (1 + np.sum((centers[1:] - center) ** 2, axis=1))
    else:
        score = np.bincount(lab[reference], minlength=n)[1:]
    return lab == (score.argmax() + 1) if score.max() > 0 else np.zeros_like(mask, dtype=bool)


def regions(rgb):
    # Stain proxy masks, requiring human review
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    purple = np.maximum(r + b - 2 * g, 0).clip(0, 255).astype("uint8")
    blurred = cv2.GaussianBlur(purple, (5, 5), 0)
    _, high = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    nucleus = component((high > 0) & (blurred >= 18))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    support = (hsv[:, :, 1] > 26) | (g < 195)
    support = (
        cv2.morphologyEx(
            (support | nucleus).astype("uint8"), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        > 0
    )
    body = component(support, nucleus)
    # Fill holes in the selected body contour
    contours, _ = cv2.findContours(
        body.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled = np.zeros_like(body, dtype=np.uint8)
    if contours:
        cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    body = filled.astype(bool) | nucleus
    masks = np.stack([nucleus, body & ~nucleus, ~body])
    area = masks.mean(axis=(1, 2))
    passes = bool((area >= [0.03, 0.04, 0.08]).all() and area[0] < 0.65 and body.mean() < 0.90)
    return masks, passes


def gradcam(model, x, class_idx):
    model.eval()
    with torch.enable_grad():
        act = model[0](x.detach().requires_grad_(True))
        logits = model[1:](act)
        gradients = torch.autograd.grad(logits[0, class_idx], act)[0]
        cam = (gradients.mean((2, 3), keepdim=True) * act).sum(1, keepdim=True).relu()
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
    return cam / max(float(cam.max()), 1e-12)


def small_gradcam(model, x, class_idx):
    model.eval()
    with torch.enable_grad():
        act = model[0][:-1](x.detach().requires_grad_(True))
        logits = model[1:](model[0][-1](act))
        gradients = torch.autograd.grad(logits[0, class_idx], act)[0]
        cam = (gradients.mean((2, 3), keepdim=True) * act).sum(1, keepdim=True).relu()
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
    return cam / max(float(cam.max()), 1e-12)


@torch.inference_mode()
def occlude(model, x, masks, cam, cls, rng):
    DEVICE = x.device
    SIZE = x.shape[-1]
    PLANES = x.shape[1] // 3
    # Equal area contiguous patches drawn inside each proxy region with matched random deletion control
    k = max(1, min(int(0.10 * SIZE * SIZE), min(int(m.sum()) for m in masks)))
    stack = x[0].permute(1, 2, 0).cpu().numpy()
    blur = np.concatenate(
        [
            cv2.GaussianBlur(stack[:, :, 3 * plane : 3 * (plane + 1)].copy(), (17, 17), 5)
            for plane in range(PLANES)
        ],
        axis=2,
    )
    replacement = torch.as_tensor(blur, device=DEVICE).permute(2, 0, 1)
    flat_cam = cam.ravel()

    def patch(mask):
        yy, xx = np.nonzero(mask)
        cy, cx = np.array([yy.mean(), xx.mean()])
        nearest = np.argsort((yy - cy) ** 2 + (xx - cx) ** 2, kind="stable")[:k]
        return yy[nearest] * SIZE + xx[nearest]

    sets = [patch(m) for m in masks]
    sets += [
        np.argsort(-flat_cam, kind="stable")[:k],
        rng.choice(SIZE * SIZE, k, replace=False),
    ]
    batch = x.repeat(len(sets) + 1, 1, 1, 1)
    for j, idx in enumerate(sets, 1):
        yy, xx = np.unravel_index(idx, (SIZE, SIZE))
        batch[j, :, yy, xx] = replacement[:, yy, xx]
    probs = model(batch).softmax(1).cpu().numpy()
    return k, probs[0, cls] - probs[1:, cls], probs[1:].argmax(1) != cls
