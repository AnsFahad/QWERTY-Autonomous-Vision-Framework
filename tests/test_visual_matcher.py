"""Mode B reference-photo matcher with a deterministic stub embedder."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from qwerty.config import MatcherConfig
from qwerty.fast_path import Candidate, EpisodeUpdate
from qwerty.schemas import ReferenceClasses
from qwerty.video_source import TimedFrame
from qwerty.visual_matcher import VisualMatcher, classify_reference, load_reference_image

FPS = 30.0
H, W = 480, 640
DIM = 64


class StubEmbedder:
    """Unit vectors keyed by a crop's centre colour: red/250 is the cosine to the reference axis,
    green picks an orthogonal axis so that different tracks are not similar to each other."""

    def __init__(self):
        self.calls = 0
        self.batch_sizes = []
        self.text_released = False

    def _vec(self, img):
        b, g, r = (int(v) for v in img[img.shape[0] // 2, img.shape[1] // 2])
        s = min(1.0, r / 250.0)
        v = np.zeros(DIM)
        v[0] = s
        v[1 + g % (DIM - 1)] = np.sqrt(max(0.0, 1 - s * s))
        return v / np.linalg.norm(v)

    def embed_images(self, images):
        self.calls += 1
        self.batch_sizes.append(len(images))
        return np.stack([self._vec(i) for i in images])

    def embed_text(self, texts):
        if self.text_released:
            raise RuntimeError("text tower released")
        out = np.zeros((len(texts), DIM))
        out[:, 0] = 1.0
        return out

    def release_text_tower(self):
        self.text_released = True


def reference_image():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:] = (0, 0, 250)  # cosine 1.0 with itself
    return img


def make(cfg=None, vlm_available=False, **kw):
    cfg = cfg or MatcherConfig(**kw)
    got, eps = [], []
    emb = StubEmbedder()
    m = VisualMatcher(cfg, emb, got.append, eps.append, vlm_available)
    m.set_reference(reference_image(), None)
    return m, emb, got, eps


def scene(objs, i):
    """objs: list of (track_id, similarity, bbox). Returns (TimedFrame, tracks)."""
    img = np.zeros((H, W, 3), np.uint8)
    tracks = []
    for tid, sim, bbox in objs:
        x1, y1, x2, y2 = bbox
        img[y1:y2, x1:x2] = (0, tid % 250, int(round(sim * 250)))
        tracks.append({"id": tid, "class_name": "car", "bbox": [float(v) for v in bbox], "time_since_update": 0})
    return TimedFrame(img, i / FPS, i), tracks


def box(k):
    """Non-overlapping 60x60 boxes on a grid."""
    col, row = k % 9, k // 9
    return (10 + col * 70, 10 + row * 70, 70 + col * 70, 70 + row * 70)


def run(m, frames_objs, start=0):
    for n, objs in enumerate(frames_objs):
        tf, tracks = scene(objs, start + n)
        m.update(tf, tracks)


def bystanders(k=3, sim=0.2):
    return [(100 + j, sim, box(j + 1)) for j in range(k)]


def test_matches_only_the_right_track():
    m, emb, got, eps = make()
    red = (1, 0.95, box(0))
    blue = (2, 0.30, box(1))
    run(m, [[red, blue] + bystanders(3)] * 60)
    assert len(got) == 1 and got[0].track_ids == (1,)
    c = got[0]
    assert isinstance(c, Candidate) and c.mode == "visual_match" and c.anomaly_type == "visual_match"
    assert c.episode_key == ("visual_match", 1) and c.similarity == pytest.approx(0.95, abs=0.01)
    assert len(c.strip) == 1 and c.bbox == [float(v) for v in box(0)] and not c.needs_vlm
    assert all(isinstance(e, EpisodeUpdate) and e.kind == "update" for e in eps)


def test_requires_two_samples():
    m, emb, got, _ = make()
    run(m, [[(1, 0.95, box(0))] + bystanders(3)] * 11)
    assert len(got) == 1 and got[0].t_sec == pytest.approx(10 / FPS) and got[0].start_sec == 0.0
    m2, _, got2, _ = make()
    run(m2, [[(1, 0.95, box(0))] + bystanders(3)] * 10)
    assert got2 == []


def test_target_present_most_of_run_still_matches():
    m, _, got, _ = make()
    frames = []
    for n in range(100):
        sample = n // 10
        objs = bystanders(3)
        if sample % 5 not in (1, 3):  # present in 60% of the samples
            objs = objs + [(1, 0.9, box(0))]
        frames.append(objs)
    run(m, frames)
    assert [c.track_ids for c in got] == [(1,)]


def test_bystanders_do_not_match():
    m, _, got, _ = make()
    four = [(100 + j, 0.78, box(j + 1)) for j in range(4)]
    run(m, [four] * 40)
    assert got == []
    run(m, [four + [(1, 0.90, box(0))]] * 40, start=40)
    assert [c.track_ids for c in got] == [(1,)]


def test_uniformly_similar_scene_no_match():
    m, _, got, _ = make()
    crowd = [(100 + j, 0.8, box(j)) for j in range(30)]
    run(m, [crowd] * 60)
    assert got == []


def test_close_runner_up_goes_to_the_vlm():
    # Real clip: the target scored 0.77 and the person beside him 0.75, under the 0.05 margin.
    pair = [(1, 0.77, box(0)), (2, 0.75, box(1))]
    m, _, got, _ = make(vlm_available=True)
    run(m, [pair] * 60)
    assert [c.track_ids for c in got] == [(1,)] and got[0].needs_vlm  # only the leader, and only once
    assert got[0].close_call
    off, _, got_off, _ = make(vlm_available=False)
    run(off, [pair] * 60)
    assert got_off == []  # without the VLM the margin still decides
    tie, _, got_tie, _ = make(vlm_available=True)
    run(tie, [[(1, 0.77, box(0)), (2, 0.77, box(1))]] * 60)
    assert got_tie == []  # no leader, nothing to verify


def test_solo_track_needs_vlm_or_solo_threshold():
    m, _, got, _ = make(vlm_available=True)
    run(m, [[(1, 0.8, box(0))]] * 30)
    assert len(got) == 1 and got[0].needs_vlm
    off, _, got_off, _ = make(vlm_available=False)
    run(off, [[(1, 0.8, box(0))]] * 30)
    assert got_off == []  # 0.8 < solo_threshold 0.85
    off2, _, got_off2, _ = make(vlm_available=False)
    run(off2, [[(1, 0.9, box(0))]] * 30)
    assert len(got_off2) == 1 and not got_off2[0].needs_vlm
    # Enough competitors: no VLM requirement even when one is available.
    m3, _, got3, _ = make(vlm_available=True)
    run(m3, [[(1, 0.9, box(0))] + bystanders(3)] * 30)
    assert len(got3) == 1 and not got3[0].needs_vlm


def test_exit_event_sets_end():
    m, _, got, eps = make()
    run(m, [[(1, 0.95, box(0))] + bystanders(3)] * 30)  # samples at frames 0, 10, 20
    run(m, [bystanders(3)] * 45, start=30)  # target gone
    exits = [e for e in eps if e.kind == "exit"]
    assert len(exits) == 1 and exits[0].episode_key == ("visual_match", 1)
    assert exits[0].t_sec == pytest.approx(20 / FPS)  # last matched sample
    # similarity collapse also exits
    m2, _, _, eps2 = make()
    run(m2, [[(1, 0.95, box(0))] + bystanders(3)] * 30)
    run(m2, [[(1, 0.2, box(0))] + bystanders(3)] * 30, start=30)
    assert [e.kind for e in eps2].count("exit") == 1


def test_drifted_match_alone_in_view_is_not_held():
    # The hold compares the match with others in view; with no one left to compare, a track drifted
    # below the exit level (for example after an ID switch onto someone else) ends like any other.
    m, _, got, eps = make(vlm_available=True)
    run(m, [[(1, 0.80, box(0)), (2, 0.55, box(1))]] * 30)
    assert [c.track_ids for c in got] == [(1,)]
    run(m, [[(1, 0.60, box(0))]] * 400, start=30)
    assert [e.kind for e in eps].count("exit") == 1


def test_matched_target_drifting_but_still_best_is_kept():
    # Real clip: walking towards the camera, the target's similarity drifted from 0.81 to 0.60 while the
    # person beside him stayed near 0.55; he was in view until the end.
    m, _, got, eps = make(vlm_available=True)
    run(m, [[(1, 0.80, box(0)), (2, 0.55, box(1))]] * 30)
    run(m, [[(1, 0.60, box(0)), (2, 0.55, box(1))]] * 60, start=30)
    assert [c.track_ids for c in got] == [(1,)]
    assert [e.kind for e in eps].count("exit") == 0 and eps[-1].t_sec == pytest.approx(80 / FPS)
    # Someone else becomes the better match: the drifted match ends.
    run(m, [[(1, 0.60, box(0)), (2, 0.66, box(1))]] * 40, start=90)
    assert [e.kind for e in eps].count("exit") == 1


def test_close_all_exits_matched():
    m, _, _, eps = make()
    run(m, [[(1, 0.95, box(0))] + bystanders(3)] * 30)
    tf, _ = scene([], 30)
    m.close_all(tf)
    assert [e.kind for e in eps][-1] == "exit" and eps[-1].t_sec == pytest.approx(20 / FPS)
    m.close_all(tf)
    assert [e.kind for e in eps].count("exit") == 1


def test_ema_smooths_single_frame_spike():
    m, _, got, _ = make()
    frames = []
    for n in range(60):
        sim = 0.99 if n == 30 else 0.5
        frames.append([(1, sim, box(0))] + bystanders(3))
    run(m, frames)
    assert got == []  # 0.4 * 0.99 + 0.6 * 0.5 = 0.696 < 0.72


def test_reference_hint_blends_text():
    cfg = MatcherConfig()
    emb = StubEmbedder()
    m = VisualMatcher(cfg, emb, lambda c: None, lambda u: None, False)
    img = np.zeros((100, 100, 3), np.uint8)
    img[:] = (0, 7, 125)  # cosine 0.5 with the text axis
    m.set_reference(img, "a red car")
    expected = (1 - cfg.text_weight) * emb._vec(img) + cfg.text_weight * np.eye(DIM)[0]
    np.testing.assert_allclose(m.reference, expected / np.linalg.norm(expected), atol=1e-6)
    assert emb.text_released


def test_reference_image_formats(tmp_path):
    rgba = np.zeros((40, 50, 4), np.uint8)
    rgba[..., 0] = 255  # red
    rgba[..., 3] = 128
    Image.fromarray(rgba).save(tmp_path / "a.png")
    img = load_reference_image(str(tmp_path / "a.png"))
    assert img.shape == (40, 50, 3) and img.dtype == np.uint8 and tuple(img[0, 0]) == (0, 0, 255)
    Image.fromarray(np.full((40, 50), 77, np.uint8)).save(tmp_path / "g.png")
    g = load_reference_image(str(tmp_path / "g.png"))
    assert g.shape == (40, 50, 3) and tuple(g[0, 0]) == (77, 77, 77)


def test_exif_rotated_reference(tmp_path):
    arr = np.zeros((50, 100, 3), np.uint8)  # 100 wide, 50 tall
    arr[:, :10] = (255, 0, 0)  # red strip on the left edge
    im = Image.fromarray(arr)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90° clockwise on display
    im.save(tmp_path / "r.jpg", exif=exif, quality=95)
    img = load_reference_image(str(tmp_path / "r.jpg"))
    assert img.shape == (100, 50, 3)
    assert img[:10, :, 2].mean() > 200  # the left edge is now the top edge


def test_tiny_reference_rejected(tmp_path):
    Image.fromarray(np.zeros((20, 100, 3), np.uint8)).save(tmp_path / "t.png")
    with pytest.raises(ValueError):
        load_reference_image(str(tmp_path / "t.png"))


def test_unreadable_reference_rejected(tmp_path):
    p = tmp_path / "x.png"
    p.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        load_reference_image(str(p))


def test_tiny_crops_skipped():
    m, emb, got, _ = make()
    run(m, [[(1, 0.95, (100, 100, 120, 120))]] * 30)  # 20 px box, 24 px padded crop
    assert emb.calls == 1 and got == []  # only the reference was embedded


def test_embedding_every_k_frames():
    m, emb, _, _ = make()
    run(m, [[(1, 0.5, box(0)), (2, 0.5, box(1))]] * 30)
    assert emb.calls == 1 + 3 and emb.batch_sizes[1:] == [2, 2, 2]  # reference, then frames 0, 10, 20


def test_classify_reference_offline():
    from qwerty.compiler import COCO_CLASSES

    class ZeroShot:
        def embed_images(self, images):
            v = np.zeros(len(COCO_CLASSES))
            v[COCO_CLASSES.index("dog")] = 0.95
            v[COCO_CLASSES.index("person")] = 0.31
            return (v / np.linalg.norm(v))[None]

        def embed_text(self, texts):
            assert texts[0] == f"a photo of a {COCO_CLASSES[0]}"
            return np.eye(len(texts))

    assert classify_reference(reference_image(), ZeroShot()) == ["dog", "person"]


def test_classify_reference_with_vlm(fake_vlm):
    fake_vlm.queue(ReferenceClasses(classes=["Dog"]))
    assert classify_reference(reference_image(), StubEmbedder(), fake_vlm) == ["dog"]
    req = fake_vlm.requests[0]
    assert req.lane == "classify" and req.effort == "low" and req.schema is ReferenceClasses and req.images == 1


def test_classify_reference_vlm_failure_falls_back(fake_vlm):
    from qwerty.compiler import COCO_CLASSES

    class ZeroShot:
        def embed_images(self, images):
            v = np.zeros(len(COCO_CLASSES))
            v[COCO_CLASSES.index("car")] = 1.0
            for name in ("bus", "truck", "train", "boat", "airplane"):
                v[COCO_CLASSES.index(name)] = 0.2  # person is not in the top 5
            return (v / np.linalg.norm(v))[None]

        def embed_text(self, texts):
            return np.eye(len(texts))

    fake_vlm.queue(None)  # unavailable
    assert classify_reference(reference_image(), ZeroShot(), fake_vlm) == ["car"]


def test_competitor_memory_constant():
    m, emb, _, _ = make(every_k_frames=1)
    img = np.zeros((H, W, 3), np.uint8)
    img[10:70, 10:70] = (0, 5, 100)
    img[10:70, 80:140] = (0, 9, 100)
    for i in range(100_000):
        tracks = [{"id": i, "class_name": "car", "bbox": [10.0, 10.0, 70.0, 70.0], "time_since_update": 0},
                  {"id": -1, "class_name": "car", "bbox": [80.0, 10.0, 140.0, 70.0], "time_since_update": 0}]
        m.update(TimedFrame(img, i / FPS, i), tracks)
    window_frames = m.cfg.competitor_window_sec * FPS
    assert len(m._competitors) <= window_frames + 2 and len(m._tracks) <= window_frames + 2


@pytest.mark.slow
def test_openclip_finds_crop_from_real_video():
    from qwerty.visual_matcher import ImageEmbedder

    video = Path("assets/realtime.mp4")
    if not video.exists():
        pytest.skip("assets/realtime.mp4 not present")
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video))
    frames = []
    for _ in range(160):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    assert len(frames) >= 160
    det = YOLO("yolov8n.pt")
    boxes = det(frames[100], classes=[2], conf=0.4, verbose=False)[0].boxes.xyxy.cpu().numpy()
    if len(boxes) < 2:
        pytest.skip("need at least two cars in frame 100")
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    target = boxes[int(np.argmax(areas))]
    x1, y1, x2, y2 = target.astype(int)
    reference = frames[100][y1:y2, x1:x2].copy()

    cfg = MatcherConfig()
    emb = ImageEmbedder(cfg.clip_model, cfg.clip_pretrained, "cuda" if _cuda() else "cpu", cfg.precision)
    others = [b for b in boxes if not np.allclose(b, target)]
    crops = [reference] + [frames[100][int(b[1]):int(b[3]), int(b[0]):int(b[2])] for b in others]
    sims = emb.embed_images(crops) @ emb.embed_images([reference])[0]
    print(f"\nself={sims[0]:.3f} others={np.round(sims[1:], 3).tolist()}")
    # Same car a few frames later scores above every other car.
    later = det(frames[110], classes=[2], conf=0.4, verbose=False)[0].boxes.xyxy.cpu().numpy()
    later_crops = [frames[110][int(b[1]):int(b[3]), int(b[0]):int(b[2])] for b in later]
    later_sims = emb.embed_images(later_crops) @ emb.embed_images([reference])[0]
    centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    nearest = int(np.argmin([np.linalg.norm([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] - centre) for b in later]))
    print(f"later sims={np.round(later_sims, 3).tolist()} nearest={nearest}")
    assert int(np.argmax(later_sims)) == nearest
    # With a hint the reference blends in the text embedding; log that distribution too.
    w = cfg.text_weight
    hinted = (1 - w) * emb.embed_images([reference])[0] + w * emb.embed_text(["a car"])[0]
    hinted /= np.linalg.norm(hinted)
    hinted_sims = emb.embed_images(later_crops) @ hinted
    print(f"hinted sims={np.round(hinted_sims, 3).tolist()}")
    assert int(np.argmax(hinted_sims)) == nearest
    emb.release_text_tower()
    with pytest.raises(RuntimeError):
        emb.embed_text(["a car"])


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def test_decompression_bomb_is_a_clear_error(tmp_path, monkeypatch):
    path = tmp_path / "big.png"
    Image.new("RGB", (400, 400)).save(path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # 160 000 px is now over twice the limit
    with pytest.raises(ValueError, match="too large"):
        load_reference_image(str(path))
