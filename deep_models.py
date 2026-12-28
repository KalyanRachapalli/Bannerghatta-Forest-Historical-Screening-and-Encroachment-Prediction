"""Optional image model builders and bounded PyTorch training helpers.

PyTorch is imported only by functions that explicitly request a deep model.
The ordinary forecast and screening paths therefore retain their base install.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np

SEED = 42
MODEL_NAMES = ("cnn", "unet", "temporal", "fusion")


def require_torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("Image models require optional dependencies; install requirements-deep.txt") from exc
    return torch, nn


def seed_everything(seed: int = SEED, *, deterministic: bool = True):
    """Seed Python, NumPy and PyTorch, including DataLoader workers."""
    torch, _ = require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def worker_seed(worker_id: int):
    torch, _ = require_torch()
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def augment_chip(image: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Flip/rotate a T,C,H,W chip; zero aspect channels under augmentation.

    Aspect sine/cosine are absolute compass directions and cannot be treated as
    scalar image bands. Excluding them only for augmented copies avoids a false
    directional signal while retaining them in unaugmented evaluation chips.
    """
    rng = rng or np.random.default_rng(np.random.randint(0, 2**32, dtype=np.uint32))
    result = np.array(image, copy=True)
    if rng.random() < .5:
        result = result[..., ::-1]
    if rng.random() < .5:
        result = result[..., ::-1, :]
    result = np.rot90(result, int(rng.integers(0, 4)), axes=(-2, -1)).copy()
    if result.shape[-3] >= 12:
        result[..., 10:12, :, :] = 0
    return result


def tiled_inference(predictor, image: np.ndarray, *, tile_size: int = 128, overlap: int = 32) -> np.ndarray:
    """Blend dense CHW predictions from overlapping tiles into one H×W map.

    ``predictor`` receives a float32 ``(1,C,tile,tile)`` array and returns a
    ``(tile,tile)`` or ``(1,tile,tile)`` score array. A floored Hann window
    avoids zero-weight edges while reducing tile seams.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or tile_size < 2 or not 0 <= overlap < tile_size:
        raise ValueError("image must be CHW; tile_size >= 2 and 0 <= overlap < tile_size")
    _, height, width = image.shape
    stride = tile_size - overlap
    rows = list(range(0, max(height - tile_size, 0) + 1, stride))
    cols = list(range(0, max(width - tile_size, 0) + 1, stride))
    if not rows or rows[-1] + tile_size < height:
        rows.append(max(0, height - tile_size))
    if not cols or cols[-1] + tile_size < width:
        cols.append(max(0, width - tile_size))
    one = np.hanning(tile_size).astype(np.float32)
    weight = np.maximum(np.outer(one, one), 1e-3)
    total = np.zeros((height, width), dtype=np.float64)
    weights = np.zeros((height, width), dtype=np.float64)
    for top in rows:
        for left in cols:
            tile = image[:, top:min(top + tile_size, height), left:min(left + tile_size, width)]
            pad_h, pad_w = tile_size - tile.shape[1], tile_size - tile.shape[2]
            tile = np.pad(tile, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
            scores = np.asarray(predictor(tile[None]), dtype=np.float32).squeeze()
            if scores.shape != (tile_size, tile_size):
                raise ValueError("predictor must return one dense tile of scores")
            actual_h, actual_w = min(tile_size, height - top), min(tile_size, width - left)
            local_weight = weight[:actual_h, :actual_w]
            total[top:top + actual_h, left:left + actual_w] += scores[:actual_h, :actual_w] * local_weight
            weights[top:top + actual_h, left:left + actual_w] += local_weight
    return (total / np.maximum(weights, 1e-12)).astype(np.float32)


def build_model(name: str, *, channels: int = 26, temporal_steps: int = 5,
                tabular_features: int = 0, width: int = 16):
    """Create one small architecture; all returned parameters are trainable."""
    if name not in (*MODEL_NAMES, "pretrained"):
        raise ValueError(f"Unknown image model {name!r}; choose {MODEL_NAMES} or pretrained")
    if name == "pretrained":
        raise RuntimeError("No pretrained encoder is configured; see docs/MODEL_SOURCES.md")
    torch, nn = require_torch()
    import torch.nn.functional as F

    def block(in_channels, out_channels):
        groups = min(8, out_channels)
        while out_channels % groups:
            groups -= 1
        return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                             nn.GroupNorm(groups, out_channels), nn.ReLU(inplace=True),
                             nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                             nn.GroupNorm(groups, out_channels), nn.ReLU(inplace=True))

    class PatchCNN(nn.Module):
        def __init__(self, fusion=False):
            super().__init__()
            self.fusion = fusion
            self.features = nn.Sequential(block(channels, width), nn.MaxPool2d(2),
                                          block(width, width * 2), nn.MaxPool2d(2),
                                          block(width * 2, width * 4), nn.MaxPool2d(2),
                                          block(width * 4, width * 4), nn.AdaptiveAvgPool2d(1))
            self.image_head = nn.Sequential(nn.Flatten(), nn.Linear(width * 4 + 1, 64), nn.ReLU())
            if fusion:
                if tabular_features < 1:
                    raise ValueError("fusion requires tabular_features > 0")
                self.tabular = nn.Sequential(nn.Linear(tabular_features, 64), nn.ReLU(), nn.Dropout(.1))
                self.head = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Dropout(.1), nn.Linear(32, 1))
            else:
                self.head = nn.Linear(64, 1)

        def embedding(self, image, horizon_years):
            anchor = image[:, -1] if image.ndim == 5 else image
            pooled = self.features(anchor).flatten(1)
            horizon = horizon_years.reshape(-1, 1).to(dtype=pooled.dtype) / 3.0
            return self.image_head(torch.cat((pooled, horizon), dim=1))

        def forward(self, image, horizon_years, tabular=None):
            embedding = self.embedding(image, horizon_years)
            if self.fusion:
                if tabular is None:
                    raise ValueError("fusion forward requires tabular features")
                return self.head(torch.cat((embedding, self.tabular(tabular)), dim=1)).squeeze(1)
            return self.head(embedding).squeeze(1)

    class TinyUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1 = block(channels, width)
            self.enc2 = block(width, width * 2)
            self.enc3 = block(width * 2, width * 4)
            self.pool = nn.MaxPool2d(2)
            self.dec2 = block(width * 6, width * 2)
            self.dec1 = block(width * 3, width)
            self.head = nn.Conv2d(width, 1, 1)
            self.horizon = nn.Linear(1, width)

        def forward(self, image, horizon_years, tabular=None):
            image = image[:, -1] if image.ndim == 5 else image
            a = self.enc1(image)
            b = self.enc2(self.pool(a))
            c = self.enc3(self.pool(b))
            d = F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False)
            d = self.dec2(torch.cat((d, b), dim=1))
            d = F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False)
            d = self.dec1(torch.cat((d, a), dim=1))
            horizon = self.horizon(horizon_years.reshape(-1, 1).to(d.dtype) / 3.0)
            return self.head(d + horizon[:, :, None, None])

    class TemporalCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Conv3d(channels, width, (3, 3, 3), padding=1), nn.BatchNorm3d(width),
                                     nn.ReLU(inplace=True), nn.Conv3d(width, width * 2, (3, 3, 3),
                                                                      stride=(1, 2, 2), padding=1),
                                     nn.BatchNorm3d(width * 2), nn.ReLU(inplace=True),
                                     nn.Conv3d(width * 2, width * 4, (3, 3, 3), stride=(1, 2, 2), padding=1),
                                     nn.BatchNorm3d(width * 4), nn.ReLU(inplace=True), nn.AdaptiveAvgPool3d(1))
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(width * 4 + 1, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, image, horizon_years, tabular=None):
            if image.ndim != 5 or image.shape[1] != temporal_steps:
                raise ValueError(f"temporal model expects B,{temporal_steps},C,H,W input")
            features = self.net(image.permute(0, 2, 1, 3, 4)).flatten(1)
            horizon = horizon_years.reshape(-1, 1).to(features.dtype) / 3.0
            return self.head(torch.cat((features, horizon), dim=1)).squeeze(1)

    return {"cnn": PatchCNN, "fusion": lambda: PatchCNN(fusion=True),
            "unet": TinyUNet, "temporal": TemporalCNN}[name]()


def masked_bce_loss(logits, target, mask, *, pos_weight=None):
    _, nn = require_torch()
    raw = nn.functional.binary_cross_entropy_with_logits(logits, target.to(logits.dtype),
                                                        reduction="none", pos_weight=pos_weight)
    weights = mask.to(raw.dtype)
    denominator = weights.sum()
    if denominator.item() == 0:
        raise ValueError("masked loss has no eligible labelled pixels")
    return (raw * weights).sum() / denominator


def train_model(model, train_loader, validation_loader, output: Path, *, epochs: int = 10,
                budget_seconds: float = 300., learning_rate: float = 1e-3,
                pos_weight: float = 1., patience: int = 3, device: str | None = None):
    """Train with spatial validation early stopping, clipping and bounded time."""
    torch, nn = require_torch()
    if epochs < 1 or budget_seconds <= 0 or patience < 1:
        raise ValueError("epochs, budget_seconds and patience must be positive")
    seed_everything()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    weight = torch.tensor([pos_weight], device=device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started, best, bad_epochs, best_epoch = time.perf_counter(), float("inf"), 0, 0
    history = []
    for epoch in range(epochs):
        if time.perf_counter() - started >= budget_seconds:
            break
        model.train()
        train_loss = 0.
        train_batches = 0
        for batch in train_loader:
            if time.perf_counter() - started >= budget_seconds:
                break
            image = batch["image"].to(device)
            horizon = batch["horizon_years"].to(device)
            tabular = batch.get("tabular")
            tabular = tabular.to(device) if tabular is not None else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
                logits = model(image, horizon, tabular)
                target = batch.get("target", batch["label"]).to(device)
                mask = batch.get("label_mask")
                if logits.ndim > 1:
                    if mask is None:
                        raise ValueError("dense U-Net training needs label_mask")
                    loss = masked_bce_loss(logits.squeeze(1), target, mask.to(device), pos_weight=weight)
                else:
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, target.to(logits.dtype),
                                                                          pos_weight=weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss.detach())
            train_batches += 1
        if time.perf_counter() - started >= budget_seconds or not train_batches:
            break
        model.eval()
        validation_loss, validation_batches = 0., 0
        with torch.no_grad():
            for batch in validation_loader:
                if time.perf_counter() - started >= budget_seconds:
                    break
                image = batch["image"].to(device)
                horizon = batch["horizon_years"].to(device)
                tabular = batch.get("tabular")
                tabular = tabular.to(device) if tabular is not None else None
                logits = model(image, horizon, tabular)
                target = batch.get("target", batch["label"]).to(device)
                if logits.ndim > 1:
                    mask = batch.get("label_mask")
                    if mask is None:
                        raise ValueError("dense U-Net validation needs label_mask")
                    loss = masked_bce_loss(logits.squeeze(1), target, mask.to(device), pos_weight=weight)
                else:
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, target.to(logits.dtype),
                                                                          pos_weight=weight)
                validation_loss += float(loss)
                validation_batches += 1
        if time.perf_counter() - started >= budget_seconds:
            break
        if not validation_batches:
            raise ValueError("spatial validation loader produced no batches")
        score = validation_loss / max(validation_batches, 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss / train_batches,
                        "validation_loss": score, "seconds": time.perf_counter() - started})
        if score < best:
            best, bad_epochs, best_epoch = score, 0, epoch + 1
            torch.save({"state_dict": model.state_dict(), "epoch": best_epoch, "seed": SEED}, output / "best.pt")
        else:
            bad_epochs += 1
        scheduler.step()
        if bad_epochs >= patience:
            break
    if best_epoch == 0:
        raise TimeoutError("Deep model budget expired before a complete training epoch")
    return model, {"best_epoch": best_epoch, "best_validation_loss": best,
                   "elapsed_seconds": time.perf_counter() - started, "history": history,
                   "device": device, "peak_cuda_bytes": int(torch.cuda.max_memory_allocated())
                   if device.startswith("cuda") else 0}
