"""SemanticSTF nearest-return projection and original point-to-pixel indices."""
import math
import torch


def project(points):
    xyz = points[:, :3].float()
    depth = torch.linalg.vector_norm(xyz, dim=1)
    pitch = torch.asin((xyz[:, 2] / depth.clamp_min(1e-6)).clamp(-1, 1)).rad2deg()
    py = torch.floor((1 - (pitch + 25) / 28) * 64).long().clamp(0, 63)
    yaw = -torch.atan2(xyz[:, 1], xyz[:, 0])
    px = torch.floor((yaw + math.pi) / (2 * math.pi) * 2048).long() % 2048
    index = py * 2048 + px
    best = torch.full((64 * 2048,), float("inf"), device=depth.device)
    best.scatter_reduce_(0, index, depth, reduce="amin")
    present = torch.isfinite(best)
    point_ids = torch.arange(len(depth), device=depth.device)
    nearest = torch.full_like(best, len(depth), dtype=torch.int64)
    nearest.scatter_reduce_(0, index, torch.where(depth == best[index], point_ids, len(depth)), reduce="amin")
    intensity = points[nearest.clamp_max(len(depth) - 1), 3].float() / 255.0
    image = torch.stack((best.masked_fill(~present, 0), intensity.masked_fill(~present, 0))).reshape(2, 64, 2048)
    return image, present.reshape(64, 2048), index
