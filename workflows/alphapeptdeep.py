"""Batch-predict unique precursors outside of the XIC workers."""
from contextlib import closing
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from artifact_identity import sha256_file
from workflows.pred_store import PredStore
from workflows.prediction_config import MODEL_SHA256, WORKER

CHANNELS = (("b", 1), ("b", 2), ("y", 1), ("y", 2))


def _infer(settings, keys):
    with TemporaryDirectory(prefix="ms2-met-apd-") as tmp:
        request = Path(tmp) / "precursors.json"
        output = Path(tmp) / "predicted.npy"
        request.write_text(json.dumps(dict(keys=keys, identity=settings.identity(),
                                           model_zip=str(settings.model_zip.resolve()))))
        try:
            subprocess.run([settings.python, str(WORKER), str(request), str(output)],
                           check=True, stderr=subprocess.PIPE, text=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", None) or str(exc)
            raise RuntimeError(f"AlphaPeptDeep failed using {settings.python}. "
                               f"Check [alphapeptdeep] python_executable and dependencies.\n"
                               f"{detail[-2000:]}") from exc
        return np.load(output, allow_pickle=False)


def _record(key, block):
    sequence, _, charge = key
    if (block.shape != (len(sequence) - 1, 4) or not np.isfinite(block).all()
            or (block < 0).any()):
        raise ValueError(f"Invalid AlphaPeptDeep intensities for {key}")
    # Zero is unpredicted in the sparse store, including for unexpected-heavy features.
    frags = {(kind, cut, z): float(value)
             for cut, row in enumerate(block)
             for (kind, z), value in zip(CHANNELS, row)
             if z <= charge and value > 0}
    if not frags:
        raise ValueError(f"No usable AlphaPeptDeep fragments for {key}")
    return {"frags": frags, "pred_rt": float("nan")}


def build_alphapeptdeep_store(settings, wanted):
    """Cache full four-channel blocks, independent of downstream y1 and top-K."""
    store = PredStore()
    store.wanted = set(wanted)
    if not settings.model_zip.is_file():
        raise FileNotFoundError(f"Missing AlphaPeptDeep model: {settings.model_zip}. "
                                "Install pretrained_models_v3.zip or set [alphapeptdeep] model_zip")
    if sha256_file(settings.model_zip) != MODEL_SHA256:
        raise ValueError(f"Unexpected AlphaPeptDeep model archive checksum: {settings.model_zip}")
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    identity = json.dumps(settings.identity(), sort_keys=True).encode()
    name = hashlib.sha256(identity).hexdigest()
    cache = settings.cache_dir / f"{name}.sqlite3"
    missing = []
    with closing(sqlite3.connect(cache, timeout=60)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS spectra (key TEXT PRIMARY KEY, block BLOB, digest TEXT)")
        for key in sorted(store.wanted):
            encoded = json.dumps(key)
            saved = db.execute("SELECT block,digest FROM spectra WHERE key=?", (encoded,)).fetchone()
            if saved is None:
                missing.append(key)
                continue
            blob, digest = saved
            if hashlib.sha256(encoded.encode() + blob).hexdigest() != digest:
                raise ValueError(f"Corrupt AlphaPeptDeep cache record in {cache} for {key}")
            store._d[key] = _record(key, np.frombuffer(blob, dtype="<f4").reshape(-1, 4))
        if missing:
            values = _infer(settings, missing)
            if values.shape != (sum(len(k[0]) - 1 for k in missing), 4):
                raise ValueError("Incorrect AlphaPeptDeep output shape")
            offset = 0
            with db:
                for key in missing:
                    stop = offset + len(key[0]) - 1
                    block = values[offset:stop].astype("<f4", copy=False)
                    store._d[key] = _record(key, block)
                    encoded, blob = json.dumps(key), block.tobytes()
                    digest = hashlib.sha256(encoded.encode() + blob).hexdigest()
                    db.execute("INSERT OR IGNORE INTO spectra VALUES (?,?,?)", (encoded, blob, digest))
                    offset = stop
    store.n_hit = len(store._d)
    logging.info("AlphaPeptDeep %s NCE %g: %d cached, %d newly predicted",
                 settings.instrument, settings.nce, store.n_hit - len(missing), len(missing))
    return store
