"""One real VLM call. Runs only with QWERTY_LIVE_API=1 and credentials in the environment."""

import os

import numpy as np
import pytest

from qwerty.config import VLMConfig
from qwerty.schemas import ModelVerdict
from qwerty.vlm_client import VLMClient

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("QWERTY_LIVE_API") != "1", reason="set QWERTY_LIVE_API=1"),
]


def test_live_verify_call_parses_and_is_cheap(tmp_path):
    img = np.full((360, 640, 3), 40, np.uint8)
    img[150:250, 250:400] = (0, 0, 220)
    vlm = VLMClient(VLMConfig(), call_log=tmp_path / "vlm_calls.jsonl")
    r = vlm.ask(
        "You review frames from a public-safety monitoring camera. Answer with the requested structure.",
        "Tile 1 is the only frame. Is there a road incident visible? Use tile 1 for every tile field.",
        [img],
        ModelVerdict,
        "low",
        60.0,
        lane="verify",
    )
    assert r.error is None, r.error
    assert isinstance(r.value, ModelVerdict)
    assert r.cost_usd < 0.05
    print(f"live call: model={r.model} cost=${r.cost_usd:.4f} latency={r.latency_sec:.1f}s")
