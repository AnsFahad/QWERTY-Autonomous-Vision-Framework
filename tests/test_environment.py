"""Environment checks: v2 dependencies are installed and safe defaults hold."""

import importlib
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pydantic
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "mod", ["anthropic", "open_clip", "lap", "clip", "pydantic", "fastapi", "python_multipart", "httpx"]
)
def test_dependency_importable(mod):
    importlib.import_module(mod)


def test_pydantic_is_v2():
    assert int(pydantic.VERSION.split(".")[0]) == 2


def test_anthropic_has_parse_with_fallbacks():
    import anthropic

    params = inspect.signature(anthropic.Anthropic(api_key="x").beta.messages.parse).parameters
    assert {"max_tokens", "output_format", "output_config", "fallbacks", "betas"} <= params.keys()


def test_autoinstall_disabled():
    env = {k: v for k, v in os.environ.items() if k != "YOLO_AUTOINSTALL"}
    out = subprocess.run(
        [sys.executable, "-c", "import qwerty, ultralytics.utils as u; print(u.AUTOINSTALL)"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "False"
