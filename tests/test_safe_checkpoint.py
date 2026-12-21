"""Reading third-party PyTorch checkpoints without running code from them."""

import argparse
import io
import os
import pickle
import zipfile

import pytest
import torch

from qwerty.models.safe_checkpoint import Inert, read_checkpoint, state_dict_and_config


def test_reads_tensors_and_plain_config(tmp_path):
    p = tmp_path / "ck.pth"
    w = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    torch.save({"model": {"head.weight": w, "head.bias": torch.ones(2)}, "config": {"head_hidden_dim": 768},
                "epoch": 3}, p)
    ck = read_checkpoint(p)
    assert torch.equal(ck["model"]["head.weight"], w)
    assert ck["config"]["head_hidden_dim"] == 768 and ck["epoch"] == 3


def test_reads_half_precision_and_shared_storage(tmp_path):
    p = tmp_path / "ck.pth"
    base = torch.randn(4, 4).half()
    torch.save({"model": {"a": base, "b": base[1:3]}}, p)
    ck = read_checkpoint(p)
    assert ck["model"]["a"].dtype == torch.float16
    assert torch.equal(ck["model"]["b"], base[1:3])


def test_lightning_prefix_stripped_and_namespace_config_read(tmp_path):
    p = tmp_path / "ck.pth"
    ns = argparse.Namespace(head_num_layers=3, use_future_prediction=True)
    torch.save({"state_dict": {"model.backbone.x": torch.zeros(1), "other": torch.ones(1)},
                "hyper_parameters": {"model": ns}}, p)
    sd, cfg = state_dict_and_config(read_checkpoint(p))
    assert set(sd) == {"backbone.x", "other"}
    assert cfg == {"head_num_layers": 3, "use_future_prediction": True}


def test_internal_format_with_config_and_namespace(tmp_path):
    p = tmp_path / "ck.pth"
    torch.save({"model": {"w": torch.zeros(2)}, "config": argparse.Namespace(frame_count=16)}, p)
    sd, cfg = state_dict_and_config(read_checkpoint(p))
    assert set(sd) == {"w"} and cfg == {"frame_count": 16}


class _Exploit:
    def __reduce__(self):
        return (os.mkdir, (os.environ["QWERTY_TEST_PWNED"],))


def _malicious_checkpoint(path, payload):
    """A torch zip checkpoint whose data.pkl calls os.mkdir when loaded by a normal unpickler."""
    buf = io.BytesIO()
    torch.save({"model": {"w": torch.zeros(1)}}, buf)
    src = zipfile.ZipFile(io.BytesIO(buf.getvalue()))
    with zipfile.ZipFile(path, "w") as out:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename.endswith("data.pkl"):
                data = pickle.dumps({"model": {}, "evil": payload}, protocol=2)
            out.writestr(item, data)


def test_code_in_the_pickle_never_runs(tmp_path, monkeypatch):
    target = tmp_path / "pwned"
    monkeypatch.setenv("QWERTY_TEST_PWNED", str(target))
    p = tmp_path / "evil.pth"
    _malicious_checkpoint(p, _Exploit())
    ck = read_checkpoint(p)
    assert not target.exists()
    assert isinstance(ck["evil"], Inert)


def test_rejects_non_checkpoint_file(tmp_path):
    p = tmp_path / "x.pth"
    p.write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        read_checkpoint(p)
