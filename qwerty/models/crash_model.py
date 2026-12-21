"""Dashcam crash model: scores 2 s windows of forward-camera video for an imminent or happening collision.

The network is BADAS-Open (Nexar, Apache-2.0): a V-JEPA 2 ViT-L video encoder (Meta, MIT), the V-JEPA 2 predictor's
tokens for the next second appended to the encoder tokens, attention pooling and an MLP head. Input: 16 frames at
8 fps, each squashed to 224 x 224, resized to 292 and centre-cropped to 256, ImageNet-normalised. Output: the
probability of the collision class after a temperature of 2, as in the original release.

Everything here is optional. The weights live in a local safetensors file made by scripts/fetch_crash_model.py,
and the model library (transformers) is imported only when the model is first used. `crash_model_status` says
why the model cannot run, so callers can fall back to the deterministic collision rule.
"""
from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_WEIGHTS = Path("models_cache") / "crash_badas_open.safetensors"
FORMAT = "qwerty-crash-v1"
FPS = 8.0
FRAMES = 16
SMALL = 224
RESIZE = 292
CROP = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TEMPERATURE = 2.0


class CrashModelError(RuntimeError):
    """The weights file cannot be used."""


def _dependency_missing() -> bool:
    return any(importlib.util.find_spec(m) is None for m in ("torch", "transformers", "safetensors"))


def crash_model_status(weights: str | Path) -> str | None:
    """None if the model can be loaded; otherwise 'not_installed' or 'missing_dependency'."""
    if not Path(weights).is_file():
        return "not_installed"
    if _dependency_missing():
        return "missing_dependency"
    return None


def small_frame(bgr: np.ndarray) -> np.ndarray:
    """The frame squashed to 224 x 224 RGB (a new array, never a view of the source)."""
    return cv2.cvtColor(cv2.resize(bgr, (SMALL, SMALL), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)


def to_model_input(frames: np.ndarray) -> np.ndarray:
    """(T, 224, 224, 3) uint8 RGB -> (T, 3, 256, 256) float32: resize to 292, centre crop 256, normalise."""
    off = (RESIZE - CROP) // 2
    mean = np.asarray(MEAN, np.float32); std = np.asarray(STD, np.float32)
    out = np.empty((len(frames), 3, CROP, CROP), np.float32)
    for i, f in enumerate(frames):
        g = cv2.resize(f, (RESIZE, RESIZE), interpolation=cv2.INTER_LINEAR)[off:off + CROP, off:off + CROP]
        out[i] = ((g.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)
    return out


def build_network(backbone_cfg: dict, head_cfg: dict) -> Any:
    """The BADAS-Open architecture with random weights (imports torch and transformers)."""
    import torch
    import torch.nn as nn
    from transformers import VJEPA2Config, VJEPA2Model

    class Pool(nn.Module):
        def __init__(self, d: int, heads: int) -> None:
            super().__init__()
            self.attention = nn.MultiheadAttention(d, heads, batch_first=True)
            self.norm = nn.LayerNorm(d)

        def forward(self, x):
            return self.norm(self.attention(x, x, x)[0]).mean(1)

    class Head(nn.Module):
        def __init__(self, d: int, hidden: int, layers: int, classes: int) -> None:
            super().__init__()
            mods: list[nn.Module] = []
            for _ in range(layers - 1):
                mods += [nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Dropout(0.0)]
                d = hidden
            mods.append(nn.Linear(d, classes))
            self.classifier = nn.Sequential(*mods)

        def forward(self, x):
            return self.classifier(x)

    class Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = VJEPA2Config(**backbone_cfg)
            self.backbone = VJEPA2Model(cfg)
            d = cfg.hidden_size
            self.temporal_processor = Pool(d, int(head_cfg.get("temporal_num_heads", 8)))
            self.classifier = Head(d, int(head_cfg.get("head_hidden_dim", 768)), int(head_cfg.get("head_num_layers", 3)),
                                   int(head_cfg.get("num_classes", 2)))
            self.future = bool(head_cfg.get("use_future_prediction", False))
            # As in the original training code: predicted seconds / seconds of present (frame_count / original_fps).
            present = float(head_cfg.get("frame_count", 16)) / float(head_cfg.get("original_fps", 4))
            self.future_frac = float(head_cfg.get("future_prediction_seconds", 1.0)) / present
            if not self.future:
                self.backbone.predictor = None

        def forward(self, x):
            h = self.backbone.get_vision_features(pixel_values_videos=x)
            h = getattr(h, "last_hidden_state", h)
            if self.future:
                b, n, d = h.shape
                f = max(int(n * self.future_frac), 1)
                ctx = torch.arange(n, device=h.device).unsqueeze(0).repeat(b, 1)
                tgt = torch.arange(n, n + f, device=h.device).unsqueeze(0).repeat(b, 1)
                padded = torch.cat([h, h.new_zeros(b, f, d)], dim=1)
                fut = self.backbone.predictor(padded, context_mask=[ctx], target_mask=[tgt]).last_hidden_state
                h = torch.cat([h, fut], dim=1)
            return self.classifier(self.temporal_processor(h))

    return Network()


def write_weights(path: str | Path, state_dict: dict, backbone_cfg: dict, head_cfg: dict, source: str = "") -> None:
    """Save weights with the settings needed to rebuild the network offline."""
    from safetensors.torch import save_file

    tensors = {k: v.detach().cpu().clone().contiguous() for k, v in state_dict.items()}
    meta = {"format": FORMAT, "backbone_config": json.dumps(backbone_cfg), "head_config": json.dumps(head_cfg),
            "source": source}
    save_file(tensors, str(path), metadata=meta)


class CrashModel:
    """Loads on first use; `score` takes (B, 16, 3, 256, 256) float32 windows and returns (B,) probabilities."""

    def __init__(self, weights: str | Path = DEFAULT_WEIGHTS, device: str = "cuda", half: bool = True) -> None:
        self.weights = Path(weights)
        self.device = device
        self.half = half
        self.net: Any = None
        self._lock = threading.Lock()

    def load(self) -> Any:
        with self._lock:
            if self.net is not None:
                return self.net
            import torch
            from safetensors import safe_open
            from safetensors.torch import load_file

            try:
                with safe_open(str(self.weights), "pt") as f:
                    meta = f.metadata() or {}
            except Exception as e:  # not a safetensors file
                raise CrashModelError(f"cannot read {self.weights}: {e}") from e
            if meta.get("format") != FORMAT:
                raise CrashModelError(f"{self.weights} is not a crash model file (run scripts/fetch_crash_model.py)")
            net = build_network(json.loads(meta["backbone_config"]), json.loads(meta["head_config"]))
            missing, unexpected = net.load_state_dict(load_file(str(self.weights)), strict=False)
            if missing or unexpected:
                raise CrashModelError(f"{self.weights} does not match the network: "
                                      f"{len(missing)} missing, {len(unexpected)} unexpected tensors")
            dtype = torch.float16 if self.half and self.device != "cpu" else torch.float32
            self._dtype = dtype
            self.net = net.to(device=self.device, dtype=dtype).eval()
            return self.net

    def score(self, windows: np.ndarray) -> np.ndarray:
        import torch

        net = self.load()
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(windows)).to(self.device, self._dtype)
            logits = net(x).float()
            return torch.softmax(logits / TEMPERATURE, dim=1)[:, 1].cpu().numpy()


HEAD_KEYS = ("num_classes", "temporal_num_heads", "head_hidden_dim", "head_num_layers", "use_future_prediction",
             "future_prediction_seconds", "frame_count", "original_fps")
SUPPORTED = {"head_type": "mlp", "temporal_method": "attention", "predictor_combination_method": "concat"}


def convert_checkpoint(src: str | Path, dst: str | Path, backbone_cfg: dict, source: str = "") -> dict:
    """Turn the original BADAS-Open .pth into our safetensors file, reading the pickle safely.
    Keeps only the tensors the network uses (no optimizer state, no duplicate predictor); returns the head
    settings. Refuses a checkpoint trained with a different head, pooling or token combination."""
    from qwerty.models.safe_checkpoint import read_checkpoint, state_dict_and_config

    sd, settings = state_dict_and_config(read_checkpoint(src))
    for key, want in SUPPORTED.items():
        if key == "predictor_combination_method" and not settings.get("use_future_prediction"):
            continue
        if settings.get(key, want) != want:
            raise CrashModelError(f"unsupported checkpoint: {key}={settings.get(key)!r}, expected {want!r}")
    head = {k: settings[k] for k in HEAD_KEYS if k in settings}
    net = build_network(backbone_cfg, head)
    wanted = net.state_dict()
    missing = [k for k in wanted if k not in sd]
    if missing:
        raise CrashModelError(f"checkpoint lacks {len(missing)} tensors, e.g. {missing[:3]}")
    bad = [k for k in wanted if tuple(sd[k].shape) != tuple(wanted[k].shape)]
    if bad:
        raise CrashModelError(f"checkpoint shapes differ for {len(bad)} tensors, e.g. {bad[:3]}")
    write_weights(dst, {k: sd[k] for k in wanted}, backbone_cfg, head, source)
    return head
