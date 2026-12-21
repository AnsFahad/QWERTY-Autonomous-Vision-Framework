"""Dashcam crash model backend: optional, lazy, and safe to be missing."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from qwerty.models import crash_model as cm


def test_status_reports_missing_weights(tmp_path):
    assert cm.crash_model_status(tmp_path / "none.safetensors") == "not_installed"


def test_status_reports_missing_dependency(tmp_path, monkeypatch):
    w = tmp_path / "w.safetensors"
    w.write_bytes(b"x")
    monkeypatch.setattr(cm, "_dependency_missing", lambda: True)
    assert cm.crash_model_status(w) == "missing_dependency"


def test_status_ok_when_file_and_dependency_present(tmp_path, monkeypatch):
    w = tmp_path / "w.safetensors"
    w.write_bytes(b"x")
    monkeypatch.setattr(cm, "_dependency_missing", lambda: False)
    assert cm.crash_model_status(w) is None


def test_importing_the_module_loads_no_model_library():
    import subprocess, sys
    code = "import sys; import qwerty.models.crash_model; print('transformers' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_small_frame_is_a_224_square_rgb_copy():
    bgr = np.zeros((90, 160, 3), np.uint8)
    bgr[..., 0] = 255  # blue in BGR
    small = cm.small_frame(bgr)
    assert small.shape == (224, 224, 3) and small.dtype == np.uint8
    assert small[0, 0].tolist() == [0, 0, 255]  # now RGB
    bgr[...] = 0
    assert small[0, 0, 2] == 255  # not a view of the source


def test_to_model_input_resizes_crops_and_normalises():
    frames = np.full((16, 224, 224, 3), 255, np.uint8)
    x = cm.to_model_input(frames)
    assert x.shape == (16, 3, 256, 256) and x.dtype == np.float32
    expect = (1.0 - np.array(cm.MEAN)) / np.array(cm.STD)
    np.testing.assert_allclose(x[0, :, 100, 100], expect, rtol=1e-5)


def test_to_model_input_matches_bilinear_resize_and_centre_crop():
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (16, 224, 224, 3), dtype=np.uint8)
    x = cm.to_model_input(frames)
    ref = cv2.resize(frames[3], (292, 292), interpolation=cv2.INTER_LINEAR)[18:274, 18:274].astype(np.float32) / 255
    np.testing.assert_allclose(x[3], ((ref - cm.MEAN) / cm.STD).transpose(2, 0, 1), atol=1e-5)


# --- the network itself, on a tiny configuration (needs the optional model dependency) -----------------------

transformers = pytest.importorskip("transformers")
torch = pytest.importorskip("torch")

TINY = dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, mlp_ratio=2.0, pred_hidden_size=16,
            pred_num_hidden_layers=1, pred_num_attention_heads=2, pred_mlp_ratio=2.0, crop_size=32, frames_per_clip=4,
            image_size=32, patch_size=16, tubelet_size=2, num_pooler_layers=1)
HEAD = dict(temporal_num_heads=2, head_hidden_dim=8, head_num_layers=3, num_classes=2, use_future_prediction=True,
            future_prediction_seconds=1.0, frame_count=16, original_fps=4)


def _tiny_weights(path: Path, head=HEAD):
    torch.manual_seed(0)
    net = cm.build_network(TINY, head)
    cm.write_weights(path, net.state_dict(), TINY, head)
    return net


def test_weights_round_trip_and_score_shape(tmp_path):
    w = tmp_path / "tiny.safetensors"
    net = _tiny_weights(w)
    model = cm.CrashModel(w, device="cpu", half=False)
    assert model.net is None  # lazy: nothing loaded yet
    x = np.random.default_rng(1).normal(size=(3, 4, 3, 32, 32)).astype(np.float32)
    p = model.score(x)
    assert p.shape == (3,) and np.all((p >= 0) & (p <= 1))
    with torch.no_grad():
        ref = torch.softmax(net.eval()(torch.from_numpy(x)) / cm.TEMPERATURE, 1)[:, 1].numpy()
    np.testing.assert_allclose(p, ref, atol=1e-5)


def test_future_tokens_change_the_score(tmp_path):
    w = tmp_path / "tiny.safetensors"
    _tiny_weights(w)
    x = np.random.default_rng(2).normal(size=(2, 4, 3, 32, 32)).astype(np.float32)
    with_future = cm.CrashModel(w, device="cpu", half=False).score(x)
    net = cm.build_network(TINY, {**HEAD, "use_future_prediction": False})
    net.load_state_dict(cm.CrashModel(w, device="cpu", half=False).load().state_dict())
    with torch.no_grad():
        without = torch.softmax(net.eval()(torch.from_numpy(x)) / cm.TEMPERATURE, 1)[:, 1].numpy()
    assert not np.allclose(with_future, without)


def test_missing_tensor_is_an_error(tmp_path):
    w = tmp_path / "tiny.safetensors"
    net = _tiny_weights(w)
    sd = {k: v for k, v in net.state_dict().items() if not k.startswith("classifier")}
    cm.write_weights(w, sd, TINY, HEAD)
    with pytest.raises(cm.CrashModelError):
        cm.CrashModel(w, device="cpu", half=False).load()


def test_file_without_our_metadata_is_an_error(tmp_path):
    from safetensors.torch import save_file
    w = tmp_path / "other.safetensors"
    save_file({"a": torch.zeros(1)}, str(w))
    with pytest.raises(cm.CrashModelError):
        cm.CrashModel(w, device="cpu", half=False).load()


@pytest.mark.slow
def test_real_weights_fit_in_two_gigabytes():
    w = cm.DEFAULT_WEIGHTS  # the installed model (the suite points QWERTY_CRASH_WEIGHTS elsewhere)
    if cm.crash_model_status(w) is not None or not torch.cuda.is_available():
        pytest.skip("crash model weights or CUDA not available")
    torch.cuda.reset_peak_memory_stats()
    model = cm.CrashModel(w)
    p = model.score(np.zeros((4, 16, 3, 256, 256), np.float32))
    assert p.shape == (4,)
    assert torch.cuda.max_memory_allocated() < 2 * 2**30


# --- converting the original checkpoint ---------------------------------------------------------------------

def _original_checkpoint(path: Path, net, **overrides):
    """A checkpoint laid out like the BADAS-Open release: weights under 'model' (with the predictor also
    registered at top level), training settings in an argparse Namespace under 'config', optimizer state."""
    import argparse
    sd = dict(net.state_dict())
    sd.update({k.replace("backbone.predictor.", "predictor.", 1): v for k, v in net.state_dict().items()
               if k.startswith("backbone.predictor.")})
    settings = dict(temporal_method="attention", head_type="mlp", predictor_combination_method="concat",
                    model_name="facebook/vjepa2-vitl-fpc16-256-ssv2", **HEAD)
    settings.update(overrides)
    torch.save({"model": sd, "config": argparse.Namespace(**settings), "optimizer": {"state": {}}, "epoch": 1}, path)


def test_convert_original_checkpoint_scores_the_same(tmp_path):
    torch.manual_seed(0)
    net = cm.build_network(TINY, HEAD).eval()
    src, dst = tmp_path / "orig.pth", tmp_path / "out.safetensors"
    _original_checkpoint(src, net)
    cm.convert_checkpoint(src, dst, TINY, source="test")
    x = np.random.default_rng(3).normal(size=(2, 4, 3, 32, 32)).astype(np.float32)
    with torch.no_grad():
        ref = torch.softmax(net(torch.from_numpy(x)) / cm.TEMPERATURE, 1)[:, 1].numpy()
    np.testing.assert_allclose(cm.CrashModel(dst, device="cpu", half=False).score(x), ref, atol=1e-5)


@pytest.mark.parametrize("override", [{"head_type": "attention"}, {"temporal_method": "lstm"},
                                      {"predictor_combination_method": "weighted_sum"}])
def test_convert_refuses_a_different_architecture(tmp_path, override):
    net = cm.build_network(TINY, HEAD)
    src = tmp_path / "orig.pth"
    _original_checkpoint(src, net, **override)
    with pytest.raises(cm.CrashModelError):
        cm.convert_checkpoint(src, tmp_path / "out.safetensors", TINY)
