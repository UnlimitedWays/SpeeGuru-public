"""Turn a NeMo `.nemo` Parakeet checkpoint into the MLX form parakeet-mlx loads.

Some Parakeet fine-tunes are published only as `.nemo`: a tar holding the
training config as YAML and the weights as a PyTorch checkpoint. parakeet-mlx
reads neither. It wants the directory mlx-community publishes for the stock
models, `config.json` plus `model.safetensors`, and that directory is exactly
this conversion: the YAML as JSON, and the same tensors with convolution
kernels moved channels-last and the LSTM's two bias vectors summed into one.

PyTorch is not imported and is not needed. The checkpoint is a zip of raw
storages plus a pickle that says how to view them, and the pickle is read by an
unpickler that resolves only the handful of names a state dict uses. Anything
else in it is refused, so a hostile checkpoint cannot run code on this Mac the
way `torch.load` without `weights_only` would let it.

The mapping was checked tensor for tensor against mlx-community's own
conversion of nvidia/parakeet-tdt_ctc-110m: every tensor identical, no key
missing or extra.
"""

import io
import json
import math
import pickle
import tarfile
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

# The storage classes a NeMo state dict is made of. A dtype outside this list
# is a checkpoint this converter has never been checked against.
_STORAGES = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}

# Tensors that exist only for training or for NeMo's own feature extractor.
# parakeet-mlx computes the mel filterbank and window itself.
_DROPPED_SUFFIXES = ("num_batches_tracked",)
_DROPPED_PREFIXES = ("preprocessor.",)

_LSTM = ".dec_rnn.lstm."


class NemoFormatError(ValueError):
    """The file is not a `.nemo` Parakeet this converter understands."""


def _rebuild_tensor(storage, offset, size, stride, *_):
    """What `torch._utils._rebuild_tensor_v2` does, in numpy, copied out.

    A view into the storage is not enough: the storage is a buffer read from
    the zip and several tensors can share one, so each gets its own memory.

    Every number here comes from the file, so each is checked before numpy is
    handed a pointer. A state dict's tensors are plain dense views of their
    storage, which is what is accepted: in bounds, one stride per dimension,
    none negative, and never more elements than the storage holds. The last
    rule is what keeps a zero stride from inflating a four-byte storage into
    gigabytes of copied output.
    """
    size, stride = tuple(size), tuple(stride)
    numbers = (offset,) + size + stride
    if not all(isinstance(n, int) and not isinstance(n, bool) for n in numbers):
        raise NemoFormatError("tensor geometry is not integral")
    if len(size) != len(stride):
        raise NemoFormatError("tensor has a different number of sizes and strides")
    if offset < 0 or min(size + stride, default=0) < 0:
        raise NemoFormatError("tensor has a negative offset, size or stride")
    if not size:
        if offset >= storage.size:
            raise NemoFormatError("tensor reaches outside its storage")
        return np.array(storage[offset], dtype=storage.dtype)
    count = math.prod(size)
    if count == 0:
        return np.zeros(size, dtype=storage.dtype)
    need = offset + sum((n - 1) * s for n, s in zip(size, stride)) + 1
    if need > storage.size:
        raise NemoFormatError("tensor reaches outside its storage")
    if count > storage.size - offset:
        raise NemoFormatError("tensor has more elements than its storage")
    view = np.lib.stride_tricks.as_strided(
        storage[offset:], shape=size,
        strides=[s * storage.itemsize for s in stride])
    return np.ascontiguousarray(view).copy()


class _StateDictUnpickler(pickle.Unpickler):
    """Reads a PyTorch state dict and nothing that could execute."""

    def __init__(self, stream, archive, prefix):
        super().__init__(stream)
        self._archive = archive
        self._prefix = prefix
        self._storages = {}

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor
        if module == "torch" and name in _STORAGES:
            return name
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        raise NemoFormatError(f"checkpoint refers to {module}.{name}, "
                              "which a plain state dict never does")

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):
            raise NemoFormatError(f"unexpected persistent id {pid!r}")
        _, kind, key, _location, _count = pid
        if kind not in _STORAGES:
            raise NemoFormatError(f"unsupported storage type {kind}")
        if key not in self._storages:
            raw = self._archive.read(f"{self._prefix}/data/{key}")
            self._storages[key] = np.frombuffer(raw, dtype=_STORAGES[kind])
        return self._storages[key]


def read_checkpoint(stream):
    """The state dict inside a PyTorch zip checkpoint, as numpy arrays."""
    with zipfile.ZipFile(stream) as archive:
        pickles = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        if len(pickles) != 1:
            raise NemoFormatError("checkpoint does not hold exactly one data.pkl")
        prefix = pickles[0][:-len("/data.pkl")]
        order = archive.read(f"{prefix}/byteorder").decode().strip() \
            if f"{prefix}/byteorder" in archive.namelist() else "little"
        if order != "little":
            raise NemoFormatError(f"{order}-endian checkpoints are not supported")
        with archive.open(pickles[0]) as data:
            state = _StateDictUnpickler(data, archive, prefix).load()
    if not isinstance(state, dict):
        raise NemoFormatError("checkpoint is not a state dict")
    if "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    bad = [k for k, v in state.items() if not isinstance(v, np.ndarray)]
    if bad:
        raise NemoFormatError(f"non-tensor entries in state dict: {bad[:3]}")
    return state


def _member(tar, suffix):
    matches = [m for m in tar.getmembers()
               if m.isfile() and Path(m.name).name.endswith(suffix)]
    if len(matches) != 1:
        raise NemoFormatError(f".nemo holds {len(matches)} files named *{suffix}")
    return matches[0]


def read_nemo(path):
    """`(config, state)` from a `.nemo` file, without unpacking it to disk."""
    import yaml

    try:
        tar = tarfile.open(path, "r:*")
    except tarfile.TarError as error:
        raise NemoFormatError(f"not a .nemo archive: {error}") from error
    with tar:
        config = yaml.safe_load(
            tar.extractfile(_member(tar, "model_config.yaml")).read())
        weights = tar.extractfile(_member(tar, "model_weights.ckpt"))
        # An uncompressed tar member is seekable, which is all zipfile needs;
        # a compressed one is not, and costs a copy in memory instead.
        if not weights.seekable():
            weights = io.BytesIO(weights.read())
        state = read_checkpoint(weights)
    if not isinstance(config, dict):
        raise NemoFormatError("model_config.yaml is not a mapping")
    return config, state


def convert_state(state):
    """NeMo tensor names and layouts to parakeet-mlx's.

    Convolutions: PyTorch keeps kernels as (out, in, *spatial), MLX as
    (out, *spatial, in). LSTM: PyTorch has input and hidden biases that are only
    ever added together; MLX keeps their sum. Everything else is unchanged.
    """
    out = {}
    lstm = {}
    for name, tensor in state.items():
        if name.endswith(_DROPPED_SUFFIXES) or name.startswith(_DROPPED_PREFIXES):
            continue
        if _LSTM in name:
            head, _, tail = name.rpartition(".")
            parts = tail.rsplit("_l", 1)
            if len(parts) != 2 or not parts[1].isdigit():
                raise NemoFormatError(f"unexpected LSTM tensor {name}")
            lstm.setdefault((head, int(parts[1])), {})[parts[0]] = tensor
            continue
        if "conv" in name and name.endswith(".weight") and tensor.ndim == 3:
            tensor = tensor.transpose(0, 2, 1)
        elif "conv" in name and name.endswith(".weight") and tensor.ndim == 4:
            tensor = tensor.transpose(0, 2, 3, 1)
        elif name.startswith("ctc_decoder.") and name.endswith(".weight") \
                and tensor.ndim == 3:
            tensor = tensor.transpose(0, 2, 1)
        out[name] = np.ascontiguousarray(tensor)

    for (head, layer), gates in lstm.items():
        need = {"weight_ih", "weight_hh", "bias_ih", "bias_hh"}
        if set(gates) != need:
            raise NemoFormatError(f"{head} layer {layer} is missing "
                                  f"{sorted(need - set(gates))}")
        base = f"{head}.{layer}"
        out[f"{base}.Wx"] = gates["weight_ih"]
        out[f"{base}.Wh"] = gates["weight_hh"]
        out[f"{base}.bias"] = gates["bias_ih"] + gates["bias_hh"]
    return out


def check_against_model(config, weights):
    """Refuse weights that do not fit the model the config describes.

    parakeet-mlx's `load_weights` is strict about names but a shape mismatch
    only surfaces later, as a broadcasting error in the middle of somebody's
    transcription. Building the model once here turns that into a failed
    install instead.
    """
    from mlx.utils import tree_flatten
    from parakeet_mlx.utils import from_config

    try:
        expected = dict(tree_flatten(from_config(config).parameters()))
    except Exception as error:
        raise NemoFormatError(f"parakeet-mlx cannot build this model: {error}") \
            from error
    missing = sorted(set(expected) - set(weights))
    extra = sorted(set(weights) - set(expected))
    if missing or extra:
        raise NemoFormatError(f"weights do not match the model: "
                              f"missing {missing[:3]}, unexpected {extra[:3]}")
    wrong = [k for k, v in expected.items()
             if tuple(v.shape) != tuple(weights[k].shape)]
    if wrong:
        k = wrong[0]
        raise NemoFormatError(f"{len(wrong)} tensors have the wrong shape, "
                              f"e.g. {k}: {weights[k].shape} vs {expected[k].shape}")


def convert_nemo(nemo_path, out_dir, metadata=None):
    """Write `config.json` and `model.safetensors` for parakeet-mlx.

    Written beside the destination and renamed into place, so a crash or a full
    disk leaves either the previous directory or nothing, never a config next
    to half a weights file that would load and then fail.
    """
    import shutil
    import tempfile

    import mlx.core as mx

    config, state = read_nemo(nemo_path)
    weights = convert_state(state)
    del state
    check_against_model(config, weights)

    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.", dir=out_dir.parent))
    try:
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        mx.save_safetensors(str(stage / "model.safetensors"),
                            {k: mx.array(v) for k, v in weights.items()},
                            metadata={k: str(v) for k, v in (metadata or {}).items()})
        if out_dir.exists():
            shutil.rmtree(out_dir)
        stage.rename(out_dir)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return out_dir
