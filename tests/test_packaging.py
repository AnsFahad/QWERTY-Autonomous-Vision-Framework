"""Container image: static checks always; the real build only with QWERTY_DOCKER=1."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# Never inside the allowed folders either: caches, weights, videos, prebuilt binaries, run logs.
NESTED = ["**/__pycache__", "**/*.pt", "**/*.pth", "**/*.onnx", "**/*.mp4", "**/*.avi",
          "**/*.dll", "**/*.a", "**/*.so", "**/*.jsonl", "**/.env", "**/.env.*"]


def dockerfile() -> list[str]:
    return (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()


def dockerignore() -> list[str]:
    return [ln.strip() for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")]


def copied_paths() -> set[str]:
    """Context paths the Dockerfile copies (sources of every COPY without --from)."""
    out = set()
    for ln in dockerfile():
        parts = ln.split()
        if parts[:1] == ["COPY"] and not any(p.startswith("--from") for p in parts):
            out.update(p.rstrip("/") for p in parts[1:-1])
    return out


def test_dockerignore_is_an_allow_list():
    # Everything is excluded first, so local files never enter the build context whatever their name.
    lines = dockerignore()
    assert lines[0] == "*"
    allowed = [ln for ln in lines if ln.startswith("!")]
    assert {ln[1:].rstrip("/") for ln in allowed} == copied_paths()
    last_allow = max(lines.index(ln) for ln in allowed)
    after = lines[last_allow + 1:]  # the last matching line wins, so these must follow the exceptions
    assert [p for p in NESTED if p not in after] == []


def test_dockerfile_has_no_secrets():
    text = "\n".join(dockerfile())
    assert not re.search(r"^\s*(ARG|ENV)\s+\S*(KEY|TOKEN|SECRET)", text, re.I | re.M)
    assert "COPY .env" not in text and "ANTHROPIC_API_KEY=" not in text
    assert not re.search(r"COPY\s+\.\s", text)  # never copy the whole context


def test_dockerfile_runs_as_non_root():
    lines = [ln.strip() for ln in dockerfile()]
    user = next(i for i, ln in enumerate(lines) if ln == "USER qwerty")
    entry = next(i for i, ln in enumerate(lines) if ln.startswith("ENTRYPOINT"))
    assert user < entry
    assert any("10001" in ln for ln in lines) and 'VOLUME ["/app/runs"]' in lines
    assert 'ENTRYPOINT ["python", "scripts/qwerty_search.py"]' in lines and 'CMD ["--help"]' in lines


def test_dockerfile_builds_native_core():
    text = "\n".join(dockerfile())
    assert "cmake --build" in text and "--target qwerty_core" in text
    assert re.search(r"COPY --from=native \S*libqwerty_core\.so /app/build/", text)


def test_dockerfile_pins_cu121_torch():
    text = "\n".join(dockerfile())
    assert "download.pytorch.org/whl/cu121" in text and "torch==2.5.1" in text and "torchvision==0.20.1" in text
    assert "-c constraints.txt -r requirements.txt" in text
    assert "YOLO_AUTOINSTALL=false" in text


def _docker(*args, timeout=3600):
    return subprocess.run(["docker", *args], capture_output=True, encoding="utf-8", errors="replace",
                          timeout=timeout, cwd=ROOT)


@pytest.mark.docker
@pytest.mark.skipif(os.environ.get("QWERTY_DOCKER") != "1", reason="set QWERTY_DOCKER=1")
def test_image_builds_and_runs():
    build = _docker("build", "-t", "qwerty:test", ".")
    assert build.returncode == 0, build.stderr[-3000:]
    helped = _docker("run", "--rm", "qwerty:test", "--help", timeout=300)
    assert helped.returncode == 0 and "--prompt" in helped.stdout
    native = _docker("run", "--rm", "--entrypoint", "python", "qwerty:test", "-c",
                     "from qwerty.native_bridge import _find_library; assert _find_library()", timeout=300)
    assert native.returncode == 0, native.stderr[-2000:]
    uid = _docker("run", "--rm", "--entrypoint", "id", "qwerty:test", "-u", timeout=300)
    assert uid.returncode == 0 and uid.stdout.strip() not in ("", "0")


def test_dockerfile_comments_name_no_key_variable():
    """The key's variable name belongs in the README; comments in the image recipe stay generic."""
    comments = [line for line in dockerfile() if line.lstrip().startswith("#")]
    assert not [c for c in comments if "_API_KEY" in c]


def test_git_requirements_are_pinned_to_a_commit():
    """A moving branch would install whatever the repository holds on the day the image is built."""
    import re

    git_lines = [line for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
                 if "git+" in line and not line.lstrip().startswith("#")]
    assert git_lines and all(re.search(r"\.git@[0-9a-f]{40}\s*$", line) for line in git_lines), git_lines
