"""Small atomic JSON utilities. No global study state or model credentials."""
import json
import os
from pathlib import Path
import tempfile
import time


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value, *, retry_log=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
        # Windows readers can briefly deny replacement while the old file is
        # still open. Keep the complete temporary payload and the old target;
        # bounded retries never truncate or delete the published JSON.
        delays = (0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)
        for attempt in range(len(delays) + 1):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as exc:
                code = getattr(exc, 'winerror', None)
                if code not in (5, 32, 33) or attempt == len(delays):
                    raise
                if retry_log is not None:
                    retry_log.append(dict(path=str(path), attempt=attempt + 1,
                                          winerror=code, wait_s=delays[attempt]))
                time.sleep(delays[attempt])
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def contained(base, relative):
    base = Path(base).resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError("record_outside_dataset")
    return path


def tupled(value):
    return tuple(tupled(v) for v in value) if isinstance(value, (list, tuple)) else value
