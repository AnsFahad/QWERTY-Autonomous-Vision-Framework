"""Read a third-party PyTorch checkpoint (.pth / .ckpt zip) without running code from it.

torch.load unpickles the file, and a pickle can call any importable function. Here the unpickler only returns
an allow-list of torch tensor-rebuild helpers, storage types and plain containers. Every other name the file
refers to (optimizer or config classes, numpy scalars, and any function an attacker names) resolves to a fresh
`Inert` placeholder class, so calling or building it only records its arguments. Tensors are read directly
from the archive's storage records.
"""
from __future__ import annotations

import collections
import io
import pickle
import warnings
import zipfile
from pathlib import Path
from typing import Any

import torch


class Inert:
    """Stands in for any object the checkpoint names that is not on the allow-list."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args, self.kwargs = args, kwargs
        self.state: Any = None

    def __setstate__(self, state: Any) -> None:
        self.state = state


_STORAGES = ("FloatStorage", "HalfStorage", "BFloat16Storage", "DoubleStorage", "LongStorage", "IntStorage",
             "ShortStorage", "CharStorage", "ByteStorage", "BoolStorage")
_ALLOWED: dict[tuple[str, str], Any] = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch._utils", "_rebuild_parameter"): torch._utils._rebuild_parameter,
    ("torch", "Size"): torch.Size,
    **{("torch", name): getattr(torch, name) for name in _STORAGES},
}
_DTYPES = {name: v for name, v in vars(torch).items() if isinstance(v, torch.dtype)}


def _placeholder(module: str, name: str) -> type:
    return type(f"Inert[{module}.{name}]", (Inert,), {})


class _Unpickler(pickle.Unpickler):
    def __init__(self, data: bytes, zf: zipfile.ZipFile, root: str) -> None:
        super().__init__(io.BytesIO(data))
        self._zf, self._root, self._storages = zf, root, {}

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _ALLOWED:
            return _ALLOWED[(module, name)]
        if module == "torch" and name in _DTYPES:
            return _DTYPES[name]
        return _placeholder(module, name)

    def persistent_load(self, pid: Any) -> Any:
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):
            raise pickle.UnpicklingError("unsupported persistent record")
        _, storage_type, key, _location, _numel = pid
        dtype = storage_type if isinstance(storage_type, torch.dtype) else getattr(storage_type, "dtype", None)
        if not isinstance(dtype, torch.dtype):
            raise pickle.UnpicklingError("unsupported storage type")
        if key not in self._storages:
            raw = bytearray(self._zf.read(f"{self._root}/data/{key}"))
            untyped = torch.UntypedStorage.from_buffer(raw, dtype=torch.uint8) if raw else torch.UntypedStorage(0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                self._storages[key] = torch.storage.TypedStorage(wrap_storage=untyped, dtype=dtype, _internal=True)
        return self._storages[key]


def read_checkpoint(path: str | Path) -> Any:
    """Load a torch zip checkpoint; non-allow-listed objects come back as `Inert` placeholders."""
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise ValueError(f"{path} is not a PyTorch zip checkpoint") from e
    with zf:
        pkl = [n for n in zf.namelist() if n.endswith("/data.pkl")]
        if len(pkl) != 1:
            raise ValueError(f"{path} is not a PyTorch zip checkpoint")
        root = pkl[0][: -len("/data.pkl")]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return _Unpickler(zf.read(pkl[0]), zf, root).load()


def _plain(obj: Any) -> dict:
    """A config written as a dict, an argparse Namespace or a similar object, as a plain dict."""
    if isinstance(obj, Inert):
        obj = obj.state
    if isinstance(obj, tuple) and len(obj) == 2 and isinstance(obj[1], dict):
        obj = obj[1]
    return {k: v for k, v in obj.items() if isinstance(k, str)} if isinstance(obj, dict) else {}


def state_dict_and_config(ck: Any) -> tuple[dict[str, torch.Tensor], dict]:
    """Model weights (a Lightning 'model.' prefix stripped) and the model's training settings."""
    if not isinstance(ck, dict):
        raise ValueError("checkpoint is not a dict")
    if "state_dict" in ck:
        raw = ck["state_dict"]; cfg = _plain(ck.get("hyper_parameters", {}))
        cfg = _plain(cfg.get("model", cfg)) or cfg
    else:
        raw = ck.get("model", ck.get("model_state_dict"))
        cfg = _plain(ck.get("config", {}))
    if not isinstance(raw, dict):
        raise ValueError("checkpoint has no model weights")
    sd = {(k[len("model."):] if k.startswith("model.") else k): v
          for k, v in raw.items() if isinstance(v, torch.Tensor)}
    return sd, cfg
