"""Download and install the optional dashcam crash model (BADAS-Open by Nexar, Apache-2.0).

The weights are in a gated Hugging Face repository: accept its terms at
https://huggingface.co/nexar-ai/BADAS-Open with your account, then log in (`hf auth login`) or set HF_TOKEN.
The script downloads one pinned file, checks its SHA-256, reads it without running code from it, keeps only the
model weights and writes models_cache/crash_badas_open.safetensors. The 4 GB download is deleted afterwards
unless --keep-download is given. Needs: pip install -r requirements-crash.txt

Usage: python scripts/fetch_crash_model.py [--out PATH] [--from-file badas_open.pth] [--keep-download]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qwerty.models.crash_model import DEFAULT_WEIGHTS, CrashModelError, convert_checkpoint  # noqa: E402

REPO = "nexar-ai/BADAS-Open"
REVISION = "8fda93711e79d72401b0a4efc151b56455885cd2"
FILE = "weights/badas_open.pth"
SHA256 = "6b1ba91504542582412fee5100a17d6e06c87cb09619efec2efc34484f7042aa"
BACKBONE = "facebook/vjepa2-vitl-fpc16-256-ssv2"
BACKBONE_REVISION = "4aa02df83918538fc21cfaf576382fa20e489a80"
_META_KEYS = {"transformers_version", "architectures", "id2label", "label2id", "_name_or_path", "dtype", "torch_dtype",
              "model_type", "return_dict", "output_hidden_states", "output_attentions", "chunk_size_feed_forward",
              "is_encoder_decoder", "problem_type"}
NOTICE = """\
Installed the dashcam crash model. Dashcam collision searches now use it; QWERTY_CRASH_MODEL=0 turns it off.
It finds crashes that involve the camera car, but raises many false alarms on normal driving (see README).
  BADAS-Open, (c) Nexar, Apache License 2.0 - https://huggingface.co/nexar-ai/BADAS-Open
  V-JEPA 2 ViT-L encoder, (c) Meta Platforms, MIT License - https://huggingface.co/facebook/vjepa2-vitl-fpc16-256-ssv2
QWERTY uses it for searching recorded footage after the fact. It is not a certified driver-assistance system.
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def backbone_config() -> dict:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(BACKBONE, revision=BACKBONE_REVISION).to_dict()
    return {k: v for k, v in cfg.items() if k not in _META_KEYS}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--from-file", type=Path, help="use an already downloaded badas_open.pth")
    ap.add_argument("--keep-download", action="store_true")
    a = ap.parse_args(argv)
    try:
        import huggingface_hub  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        print("error: missing packages; run: pip install -r requirements-crash.txt", file=sys.stderr)
        return 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    download_dir = a.out.parent / ".download"
    src = a.from_file
    if src is None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        try:
            src = Path(hf_hub_download(REPO, FILE, revision=REVISION, local_dir=download_dir))
        except (GatedRepoError, RepositoryNotFoundError):
            print(f"error: no access to {REPO}. Accept its terms at https://huggingface.co/{REPO}, "
                  "then run `hf auth login` or set HF_TOKEN.", file=sys.stderr)
            return 3
    if sha256(src) != SHA256:
        print(f"error: {src} is not the expected file (SHA-256 mismatch)", file=sys.stderr)
        return 4
    tmp = a.out.with_suffix(".partial")
    try:
        head = convert_checkpoint(src, tmp, backbone_config(), source=f"{REPO}@{REVISION}")
    except CrashModelError as e:
        tmp.unlink(missing_ok=True)
        print(f"error: {e}", file=sys.stderr)
        return 5
    tmp.replace(a.out)
    if a.from_file is None and not a.keep_download:
        shutil.rmtree(download_dir, ignore_errors=True)
    print(f"wrote {a.out} (head {head})")
    print(NOTICE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
