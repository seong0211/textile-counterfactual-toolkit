"""Keep normalized-space metrics separate from the display mask threshold."""
import numpy as np
import torch
from .preserved_training import compute_pix_changed_per_sample, pixel_to_255

def image_metrics(original, modified):
    mse = (modified - original).square().flatten(1).mean(1)
    count = compute_pix_changed_per_sample(original, modified, thr=0.01)
    area = original.shape[-1] * original.shape[-2]
    return [{'mse_normalized': float(m), 'changed_pixels': int(n),
             'changed_percent': float(n) / area * 100} for m, n in zip(mse.cpu(), count.cpu())]

def difference_mask(original, modified, threshold=15):
    """Binary mask on rounded 8-bit RGB; strictly greater than threshold."""
    return ((pixel_to_255(modified) - pixel_to_255(original)).abs().amax(1) > threshold).to(torch.uint8) * 255

def prediction_metrics(original_probabilities, modified_probabilities, target, mse, mse_lambda=10.0):
    original = np.asarray(original_probabilities, dtype=np.float32)
    modified = np.asarray(modified_probabilities, dtype=np.float32)
    for p in [original, modified]:
        if p.shape != (11,) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.isclose(p.sum(), 1, atol=2e-6):
            raise ValueError('Invalid eleven-class probability vector.')
    pred = int(modified.argmax())
    reward = float(np.minimum(modified[target], np.float32(.99)) - original[target])
    return dict(original_pred_class=int(original.argmax()), predicted_class=pred,
                target_hit=int(pred == target), cap_achievement=int(float(modified[target]) >= .99),
                original_target_probability=float(original[target]), target_probability=float(modified[target]),
                reward=reward, native_loss=1 - reward / (1 + mse_lambda * mse),
                reference_loss=1 - reward / (1 + 10 * mse))
