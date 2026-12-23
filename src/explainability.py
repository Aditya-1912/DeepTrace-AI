import cv2
import numpy as np
import torch
from PIL import Image

from .preprocessing import transform


def gradcam(model, crop, target, size=224):
    """Explain the signed logit, including when all backbone weights are frozen."""
    if target not in (0, 1):
        raise ValueError("Binary target required")
    model.eval()
    activations = []
    handle = model.features[-1].register_forward_hook(lambda m, x, out: activations.append(out))
    try:
        with torch.enable_grad():
            x = (
                transform(size)(crop)
                .unsqueeze(0)
                .to(next(model.parameters()).device)
                .requires_grad_(True)
            )
            z = model(x).reshape(())
            a = activations[-1]
            g = torch.autograd.grad(z if target else -z, a)[0]
            raw = torch.relu((a * g.mean(dim=(2, 3), keepdim=True)).sum(dim=1))
            raw = torch.nn.functional.interpolate(
                raw[:, None], (size, size), mode="bilinear", align_corners=False
            )[0, 0]
            if not torch.isfinite(raw).all():
                raise FloatingPointError("Nonfinite activation map")
            raw = raw - raw.min()
            return (raw / raw.max().clamp_min(1e-12)).detach().cpu().numpy()
    finally:
        handle.remove()


def visualize(crop, cam):
    pixels = np.uint8(255 * cam)
    heat = Image.fromarray(cv2.applyColorMap(pixels, cv2.COLORMAP_TURBO)[:, :, ::-1].copy())
    base = crop.resize(heat.size)
    return heat, Image.blend(base, heat, 0.43) if pixels.any() else base
