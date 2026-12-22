"""Offline AlphaPeptDeep worker. Also runs under a standalone Python 3.11."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def precursor_table(keys, instrument, nce):
    names = {("C", 4): "Carbamidomethyl@C", ("M", 35): "Oxidation@M"}
    rows = []
    for index, (sequence, mods, charge) in enumerate(keys):
        if (len(sequence) < 2 or set(sequence) - set("ACDEFGHIKLMNPQRSTVWY")
                or charge <= 0):
            raise ValueError(f"Unsupported precursor {sequence!r}, z={charge}")
        labels, sites = [], []
        for pos, uid in mods:
            name = names.get((sequence[pos], uid)) if 0 <= pos < len(sequence) else None
            if not name:
                raise ValueError(f"Unsupported modification UniMod:{uid} at zero-based "
                                 f"site {pos} of {sequence} for AlphaPeptDeep")
            if str(pos + 1) in sites:
                raise ValueError(f"Duplicate modification site {pos} of {sequence}")
            labels.append(name)
            sites.append(str(pos + 1))
        rows.append((index, sequence, charge, ";".join(labels), ";".join(sites)))
    frame = pd.DataFrame(rows, columns=["key_id", "sequence", "charge", "mods", "mod_sites"])
    frame["instrument"] = instrument
    frame["nce"] = float(nce)
    return frame


def predict(manager, keys, identity):
    frame = precursor_table(keys, identity["instrument"], identity["nce"])
    # predict_ms2 may sort the input in place. Restore request order by key_id.
    values = manager.predict_ms2(frame, batch_size=512)[identity["channels"]].to_numpy()
    if sorted(frame.key_id) != list(range(len(keys))):
        raise ValueError("AlphaPeptDeep changed the set of precursor keys")
    parts = [None] * len(keys)
    for row in frame.itertuples():
        seq, _, charge = keys[row.key_id]
        start, stop = row.frag_start_idx, row.frag_stop_idx
        if (row.sequence != seq or row.charge != charge or not 0 <= start < stop <= len(values)
                or stop - start != len(seq) - 1):
            raise ValueError("AlphaPeptDeep returned an invalid fragment range or identity")
        parts[row.key_id] = values[start:stop]
    return np.concatenate(parts).astype("<f4", copy=False)


def main(request, output):
    job = json.loads(Path(request).read_text())
    ident = job["identity"]
    model = Path(job["model_zip"])
    if hashlib.sha256(model.read_bytes()).hexdigest() != ident["weights_sha256"]:
        raise ValueError("Unexpected AlphaPeptDeep model archive checksum")
    if version("peptdeep") != ident["peptdeep"]:
        raise ValueError(f"Expected peptdeep=={ident['peptdeep']}, got {version('peptdeep')}")
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    import torch
    from peptdeep.pretrained_models import ModelManager, get_model_zip_file_path, global_settings

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    global_settings["local_model_zip_name"] = str(model.resolve())
    if Path(get_model_zip_file_path()).resolve() != model.resolve():
        raise RuntimeError("AlphaPeptDeep did not select the specified model archive")
    manager = ModelManager(device="cpu")
    manager.verbose = False
    np.save(output, predict(manager, job["keys"], ident), allow_pickle=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
