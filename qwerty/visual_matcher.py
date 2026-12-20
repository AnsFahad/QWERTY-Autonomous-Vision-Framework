"""Mode B: find the object or person shown in a reference photo.

Track crops are embedded with OpenCLIP every few frames and compared with
the reference embedding. A track matches only when its smoothed similarity
is high, has been seen at least twice, and clearly beats every other track
seen recently. A lone track with no competitors needs VLM confirmation, or
a stricter threshold when no VLM is available.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from qwerty.compiler import COCO_CLASSES
from qwerty.config import MatcherConfig
from qwerty.fast_path import Candidate, EpisodeUpdate, next_candidate_id, strip_copy
from qwerty.schemas import ReferenceClasses
from qwerty.video_source import TimedFrame

__all__ = ["ImageEmbedder", "VisualMatcher", "load_reference_image", "classify_reference"]

MIN_REFERENCE_PX = 32
CROP_PAD = 0.10
GONE_EXIT_SEC = 1.0
ZERO_SHOT_MIN_PROB = 0.15
ZERO_SHOT_LOGIT_SCALE = 100.0
CLASSIFY_TIMEOUT_SEC = 30.0
FP32_MIN_VRAM_GB = 6.0
# A matched track whose similarity drifts below the exit level (pose and framing change as a person walks)
# stays matched while it is still the most similar track in view and above this floor. On a real clip the
# target drifted to 0.60 while the person beside him stayed near 0.55.
MATCH_HOLD_FLOOR = 0.5

CLASSIFY_SYSTEM = (
    "You assist a public-safety monitoring system. Given a reference photo, name what an "
    "open-vocabulary object detector should look for."
)
CLASSIFY_TEXT = (
    "List 1 to 3 short, lower-case object class names (for example 'car', 'person', 'backpack') "
    "that best describe the main subject of this reference photo."
)


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


# ---------------------------------------------------------------- embedder

class ImageEmbedder:
    """OpenCLIP image/text embeddings. fp16 on CUDA; fp32 on CPU when VRAM is short."""

    def __init__(self, model_name: str, pretrained: str, device: str, precision: str = "fp16",
                 cpu_below_free_vram_gb: float = 1.5):
        import open_clip
        import torch

        self._torch = torch
        dev = str(device)
        total_gb = 0.0
        if dev.startswith("cuda"):
            if not torch.cuda.is_available():
                dev = "cpu"
            else:
                free, total = torch.cuda.mem_get_info()
                total_gb = total / 2**30
                if free / 2**30 < cpu_below_free_vram_gb:
                    dev = "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        model.eval().to(dev)
        # Small GPUs always run fp16 weights; fp32 only on CPU or on GPUs with >= 6 GB.
        self.half = dev.startswith("cuda") and (precision == "fp16" or total_gb < FP32_MIN_VRAM_GB)
        if self.half:
            model.half()
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.device = dev
        self._text_released = False

    def embed_images(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        batch = torch.stack([self.preprocess(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
                             for im in images_bgr]).to(self.device)
        if self.half:
            batch = batch.half()
        with torch.no_grad():
            feats = self.model.encode_image(batch)
            feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy()

    def embed_text(self, texts: list[str]) -> np.ndarray:
        if self._text_released:
            raise RuntimeError("text tower released")
        torch = self._torch
        tokens = self.tokenizer(texts).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
            feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy()

    def release_text_tower(self) -> None:
        m = self.model
        if hasattr(m, "text"):  # CustomTextCLIP
            m.text = None
        else:  # CLIP (ViT-B-32, ViT-L-14)
            m.transformer = None
            m.token_embedding = None
            m.ln_final = None
        self._text_released = True
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


# ---------------------------------------------------------------- reference

def load_reference_image(path: str) -> np.ndarray:
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            rgb = np.asarray(im.convert("RGB"))
    except Image.DecompressionBombError as e:
        raise ValueError("reference image is too large (too many pixels)") from e
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"cannot read reference image: {type(e).__name__}") from e
    if min(rgb.shape[:2]) < MIN_REFERENCE_PX:
        raise ValueError(f"reference image is too small (short side < {MIN_REFERENCE_PX} px)")
    return np.ascontiguousarray(rgb[:, :, ::-1])


def classify_reference(image_bgr: np.ndarray, embedder, vlm=None) -> list[str]:
    """Detector classes for the reference photo. Call before ``release_text_tower``."""
    if vlm is not None and getattr(vlm, "available", True):
        try:
            r = vlm.ask(CLASSIFY_SYSTEM, CLASSIFY_TEXT, [image_bgr], ReferenceClasses, "low",
                        CLASSIFY_TIMEOUT_SEC, "classify")
            if r.value is not None:
                return list(r.value.classes)
        except Exception:
            pass  # zero-shot fallback below
    img = _normalise(embedder.embed_images([image_bgr])[0])
    text = _normalise(embedder.embed_text([f"a photo of a {name}" for name in COCO_CLASSES]))
    logits = ZERO_SHOT_LOGIT_SCALE * (text @ img)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    order = list(np.argsort(-probs, kind="stable"))
    out = [COCO_CLASSES[i] for i in order[:3] if probs[i] >= ZERO_SHOT_MIN_PROB] or [COCO_CLASSES[order[0]]]
    if "person" not in out and COCO_CLASSES.index("person") in order[:5]:
        out.append("person")
    return out


# ---------------------------------------------------------------- matcher

@dataclass
class _Track:
    first_t: float
    last_seen: float
    ema: float = 0.0
    n: int = 0
    matched: bool = False
    last_match_t: float = 0.0


class VisualMatcher:
    def __init__(self, cfg: MatcherConfig, embedder, emit: Callable[[Candidate], None],
                 on_episode: Callable[[EpisodeUpdate], None], vlm_available: bool):
        self.cfg = cfg
        self.embedder = embedder
        self.emit = emit
        self.on_episode = on_episode
        self.vlm_available = vlm_available
        self.reference: np.ndarray | None = None
        self._tracks: OrderedDict[int, _Track] = OrderedDict()  # ordered by last_seen
        self._competitors: OrderedDict[int, tuple[float, float]] = OrderedDict()  # id -> (t, ema), by t
        self._frames = 0

    def set_reference(self, image_bgr: np.ndarray, hint: str | None) -> None:
        ref = _normalise(self.embedder.embed_images([image_bgr])[0])
        if hint:
            w = self.cfg.text_weight
            ref = _normalise((1 - w) * ref + w * _normalise(self.embedder.embed_text([hint])[0]))
        self.reference = ref
        self.embedder.release_text_tower()

    def update(self, tf: TimedFrame, tracks: list[dict]) -> None:
        if self.reference is None:
            raise RuntimeError("set_reference() must be called before update()")
        t = tf.t_sec
        fresh = [tr for tr in tracks if tr.get("time_since_update", 0) == 0]
        for tr in fresh:
            st = self._tracks.get(tr["id"])
            if st is None:
                st = self._tracks[tr["id"]] = _Track(first_t=t, last_seen=t)
            st.last_seen = t
            self._tracks.move_to_end(tr["id"])
        due = self._frames % max(1, self.cfg.every_k_frames) == 0
        self._frames += 1
        if due:
            self._embed(tf, fresh)
        self._exit_gone(t)
        self._prune(t)

    def close_all(self, tf: TimedFrame) -> None:
        for tid, st in list(self._tracks.items()):
            if st.matched:
                self.on_episode(EpisodeUpdate(("visual_match", tid), "exit", st.last_match_t))
                del self._tracks[tid]

    # -- internals --------------------------------------------------------
    def _embed(self, tf: TimedFrame, fresh: list[dict]) -> None:
        cfg = self.cfg
        crops, ids = [], []
        for tr in fresh:
            crop = _crop(tf.frame, tr["bbox"])
            if crop is not None and min(crop.shape[:2]) >= cfg.min_crop_px:
                crops.append(crop)
                ids.append(tr)
        if not crops:
            return
        sims = _normalise(self.embedder.embed_images(crops)) @ self.reference
        t = tf.t_sec
        for tr, s in zip(ids, sims):
            st = self._tracks[tr["id"]]
            st.ema = float(s) if st.n == 0 else cfg.ema_alpha * float(s) + (1 - cfg.ema_alpha) * st.ema
            st.n += 1
            self._competitors[tr["id"]] = (t, st.ema)
            self._competitors.move_to_end(tr["id"])
        self._prune_competitors(t)
        for tr in ids:
            self._decide(tf, tr, self._tracks[tr["id"]])

    def _decide(self, tf: TimedFrame, tr: dict, st: _Track) -> None:
        cfg, tid, t = self.cfg, tr["id"], tf.t_sec
        if st.matched:
            others = [e for k, (_, e) in self._competitors.items() if k != tid]
            leads = bool(others) and st.ema > max(others)  # alone in view, there is nothing to lead
            if st.ema < cfg.sim_threshold - cfg.exit_margin and not (leads and st.ema >= MATCH_HOLD_FLOOR):
                self.on_episode(EpisodeUpdate(("visual_match", tid), "exit", st.last_match_t))
                del self._tracks[tid]
                return
            st.last_match_t = t
            self.on_episode(EpisodeUpdate(("visual_match", tid), "update", t))
            return
        if st.ema < cfg.sim_threshold or st.n < 2:
            return
        others = [e for k, (_, e) in self._competitors.items() if k != tid]
        best_other = max(others) if others else 0.0
        needs_vlm = False
        close_call = st.ema - best_other < cfg.margin
        if close_call:
            # Too close to call by similarity alone: only the clear leader may go to a side-by-side VLM check.
            if not self.vlm_available or st.ema <= best_other:
                return
            needs_vlm = True
        elif len(others) < cfg.min_competitors:
            if self.vlm_available:
                needs_vlm = True
            elif st.ema < cfg.solo_threshold:
                return
        st.matched, st.last_match_t = True, t
        self.emit(Candidate(
            candidate_id=next_candidate_id(), mode="visual_match", anomaly_type="visual_match", track_ids=(tid,),
            episode_key=("visual_match", tid), t_sec=t, start_sec=st.first_t, frame_idx=tf.frame_idx,
            bbox=[float(v) for v in tr["bbox"]], detail=f"similarity {st.ema:.3f}", strip=[strip_copy(tf)],
            similarity=st.ema, wall_clock=tf.wall_clock, needs_vlm=needs_vlm, close_call=close_call))

    def _exit_gone(self, t: float) -> None:
        for tid, st in list(self._tracks.items()):
            if st.matched and t - st.last_seen > GONE_EXIT_SEC:
                self.on_episode(EpisodeUpdate(("visual_match", tid), "exit", st.last_match_t))
                del self._tracks[tid]

    def _prune_competitors(self, t: float) -> None:
        window = self.cfg.competitor_window_sec
        while self._competitors:
            tid, (ts, _) = next(iter(self._competitors.items()))
            if t - ts <= window:
                break
            self._competitors.popitem(last=False)

    def _prune(self, t: float) -> None:
        window = self.cfg.competitor_window_sec
        while self._tracks:
            tid, st = next(iter(self._tracks.items()))
            if t - st.last_seen <= window or st.matched:
                break
            self._tracks.popitem(last=False)
        self._prune_competitors(t)


def _crop(frame: np.ndarray, bbox) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    px, py = (x2 - x1) * CROP_PAD, (y2 - y1) * CROP_PAD
    a, b = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
    c, d = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
    if c <= a or d <= b:
        return None
    return frame[b:d, a:c]
