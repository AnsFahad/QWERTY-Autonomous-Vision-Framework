"""Real VLM calls. Run only with QWERTY_LIVE_API=1 and credentials in the environment.

The default-provider test uses QWERTY_VLM_MODEL (or the default model). The Google tests run when
GOOGLE_API_KEY or GEMINI_API_KEY is set, on QWERTY_LIVE_GOOGLE_MODEL (default gemini-3.8-flash).
"""

import os

import numpy as np
import pytest

from qwerty.compiler import compile_prompt
from qwerty.config import VLMConfig
from qwerty.schemas import ModelVerdict
from qwerty.vlm_client import GOOGLE_KEY_VARS, VLMClient

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("QWERTY_LIVE_API") != "1", reason="set QWERTY_LIVE_API=1"),
]
GOOGLE_MODEL = os.environ.get("QWERTY_LIVE_GOOGLE_MODEL") or "gemini-3.8-flash"
needs_google_key = pytest.mark.skipif(not any(os.environ.get(v, "").strip() for v in GOOGLE_KEY_VARS),
                                      reason="set GOOGLE_API_KEY or GEMINI_API_KEY")


def _verify_call(cfg: VLMConfig, tmp_path):
    img = np.full((360, 640, 3), 40, np.uint8)
    img[150:250, 250:400] = (0, 0, 220)
    vlm = VLMClient(cfg, call_log=tmp_path / "vlm_calls.jsonl")
    return vlm.ask(
        "You review frames from a public-safety monitoring camera. Answer with the requested structure.",
        "Tile 1 is the only frame. Is there a road incident visible? Use tile 1 for every tile field.",
        [img],
        ModelVerdict,
        "low",
        60.0,
        lane="verify",
    )


def _check(r):
    assert r.error is None, r.error
    assert isinstance(r.value, ModelVerdict)
    assert r.cost_usd < 0.05
    print(f"live call: model={r.model} tokens={r.input_tokens}/{r.output_tokens} cost=${r.cost_usd:.4f} "
          f"latency={r.latency_sec:.1f}s")


def test_live_verify_call_parses_and_is_cheap(tmp_path):
    r = _verify_call(VLMConfig(), tmp_path)
    if r.error == "unavailable:no_credentials":
        pytest.skip("no credentials for the configured model")
    _check(r)


@needs_google_key
def test_live_google_verify_call_parses_and_is_cheap(tmp_path):
    _check(_verify_call(VLMConfig(model=GOOGLE_MODEL), tmp_path))


@needs_google_key
def test_live_google_compiles_a_plan(tmp_path):
    cfg = VLMConfig(model=GOOGLE_MODEL)
    vlm = VLMClient(cfg, call_log=tmp_path / "vlm_calls.jsonl")
    plan = compile_prompt("two cars collide at an intersection", vlm, cfg)
    assert plan.source == "llm", plan.source_reason
    assert plan.yolo_classes
    print(f"plan: classes={plan.yolo_classes} rules={[r.type for r in plan.fast_rules]} "
          f"spent=${vlm.stats()['spent_usd']:.4f}")
