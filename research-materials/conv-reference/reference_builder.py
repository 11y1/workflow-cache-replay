"""Build one pinned reference from a frozen request and source files only."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import time

import numpy as np
from threadpoolctl import threadpool_limits


SCHEMA = "direct-lowpass-reference-v1"


def encoded(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def implementation():
    from numpy.core import _multiarray_umath
    binary = Path(_multiarray_umath.__file__)
    with binary.open("rb") as stream:
        kernel_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(algorithm="numpy.convolve/full/float64", numpy=np.__version__,
                python=platform.python_version(), core_binary_sha256=kernel_sha,
                builder_sha256=sha(Path(__file__).read_bytes()), schema=SCHEMA)


def locations(root, request):
    key = sha(encoded(request))
    return root / "pins" / (key + ".sha256"), root / "objects" / key


def build(request_path, sources, root):
    started = time.perf_counter()
    request = json.loads(request_path.read_bytes())
    identity = implementation()
    names = [*request["signal_files"], request["window_file"]]
    if (request["schema"] != "lowpass-request-v1" or len(names) != len(set(names))
            or set(names) != set(request["inputs"]) or any(Path(n).name != n for n in names)):
        raise ValueError("invalid reference request")
    acquired = []
    source_bytes = 0
    for name in names:
        raw = (sources / name).read_bytes()
        if sha(raw) != request["inputs"][name]:
            raise ValueError("source digest mismatch: " + name)
        values = np.load(io.BytesIO(raw), allow_pickle=False)
        if values.ndim != 1 or values.dtype != np.float64 or not np.isfinite(values).all():
            raise ValueError("invalid original float64 source")
        acquired.append(values)
        source_bytes += len(raw)
    signal, window = np.concatenate(acquired[:-1]), acquired[-1]
    if (len(signal) != request["parameters"]["length"] or
            len(window) != request["parameters"]["window_length"]):
        raise ValueError("source lengths differ from the request")
    before_kernel = time.perf_counter()
    values = np.asarray(np.convolve(signal, window, mode="full"), dtype="<f8")
    after_kernel = time.perf_counter()
    if not np.isfinite(values).all():
        raise ValueError("non-finite direct reference")
    pin, folder = locations(root, request)
    folder.mkdir(parents=True, exist_ok=False)
    pin.parent.mkdir(parents=True, exist_ok=True)
    path = folder / "reference.npy"
    np.save(path, values, allow_pickle=False)
    raw = path.read_bytes()
    receipt = dict(schema=SCHEMA, request=request, implementation=identity,
                   length=len(values), array_bytes=len(raw), npy_sha256=sha(raw))
    manifest = encoded(receipt)
    (folder / "receipt.json").write_bytes(manifest)
    # Publishing the trusted pin is the last write. Double registration is an error.
    with pin.open("xb") as stream:
        stream.write((sha(manifest) + "\n").encode("ascii"))
    return dict(worker_s=time.perf_counter() - started, source_bytes=source_bytes,
                source_setup_s=before_kernel - started, kernel_s=after_kernel - before_kernel,
                reference_bytes=len(raw), manifest_bytes=len(manifest), pin_bytes=pin.stat().st_size,
                receipt_sha256=sha(manifest), implementation=identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(build(args.request, args.sources, args.registry), allow_nan=False))
