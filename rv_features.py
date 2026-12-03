"""Range-view channels computed from the decoded SemanticSTF projection."""
import math

import torch


def range_view_features(r, intensity, mask):
    """Return five float32 channels from range in metres and normalized intensity."""
    valid = mask.bool()
    zero = r.new_zeros((), dtype=torch.float32)
    ranges = torch.where(valid, r.float(), zero)
    intensity = torch.where(valid, intensity.float(), zero)
    height = r.shape[1]
    row = torch.arange(height, device=r.device, dtype=torch.float32)
    pitch = (3.0 - (row + 0.5) * 28.0 / height) * (math.pi / 180.0)
    relative_height = (ranges * pitch.sin()[None, :, None] / 3.0).clamp(-2.0, 2.0)
    jump = torch.zeros_like(ranges)
    for shift in (-1, 1):
        neighbor = torch.roll(ranges, shift, dims=-1)
        both = valid & torch.roll(valid, shift, dims=-1)
        relative = (ranges - neighbor).abs() / torch.maximum(ranges, neighbor).clamp_min(1.0)
        jump = torch.maximum(jump, torch.where(both, relative, zero))
    return torch.stack((ranges.log1p() / math.log(81.0), intensity, relative_height,
                        valid.float(), jump), dim=1)
