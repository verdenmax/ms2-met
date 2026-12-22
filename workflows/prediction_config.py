"""Resolve the optional MS2 source without importing a prediction runtime."""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys

# Version and weights exercised with the HeLa comparisons. The worker checks both
# before constructing ModelManager, which otherwise may download weights.
VERSION = "1.5.1"
MODEL_SHA256 = "345cb24154843ad320181b6feaeaf6e7a284d88f1b52dfe9648e0aa5d594b958"
WORKER = Path(__file__).with_name("alphapeptdeep_worker.py")
INSTRUMENTS = {s.upper(): s for s in ("QE", "Lumos", "timsTOF", "SciexTOF", "ThermoTOF")}
INSTRUMENTS.update(dict.fromkeys(
    ("QEHF", "QEHFX", "QE+", "QEXACTIVE", "QEXACTIVEHF", "QEXACTIVEHFX",
     "EXPLORIS", "EXPLORIS480"), "QE"))
INSTRUMENTS.update(dict.fromkeys(
    ("ASTRAL", "FUSION", "ECLIPSE", "VELOS", "ELITE", "ORBITRAPTRIBRID", "THERMOTRIBRID"), "Lumos"))


def prediction_source(config):
    source = config.get("speclib", "source", fallback=None)
    if source is None:
        return "ppred" if config.get("speclib", "speclib_dir", fallback="").strip() else "none"
    source = source.strip().lower()
    if source in ("off", "disabled"):
        return "none"
    if source not in ("alphapeptdeep", "ppred", "none"):
        raise ValueError("[speclib] source must be alphapeptdeep, ppred or none")
    return source


def y1_policy(config):
    default = "drop" if prediction_source(config) == "alphapeptdeep" else "keep"
    policy = config.get("speclib", "y1_policy", fallback=default).strip().lower()
    if policy not in ("drop", "keep", "half"):
        raise ValueError("[speclib] y1_policy must be drop, keep or half")
    return policy


@dataclass(frozen=True)
class PeptDeepSettings:
    instrument: str
    nce: float
    python: str
    model_zip: Path
    cache_dir: Path

    @classmethod
    def from_config(cls, config):
        section = "alphapeptdeep"
        if not config.has_section(section):
            raise ValueError("source=alphapeptdeep requires [alphapeptdeep] instrument and nce")
        opts = config[section]
        name = "".join(opts.get("instrument", "").upper().split())
        if name not in INSTRUMENTS:
            raise ValueError("Unknown [alphapeptdeep] instrument. Specify QE, Lumos, "
                             "timsTOF, SciexTOF or ThermoTOF")
        nce = opts.getfloat("nce", fallback=math.nan)
        if not math.isfinite(nce) or not 0 < nce <= 100:
            raise ValueError("[alphapeptdeep] nce must be in (0, 100] in NCE units")
        if opts.get("model", "generic").lower() != "generic":
            raise ValueError("Only [alphapeptdeep] model=generic is supported")
        if opts.get("fragmentation", "HCD").upper() != "HCD":
            raise ValueError("Only HCD fragmentation is supported for AlphaPeptDeep")
        work = config.get("general", "work_directory", fallback="workspace")
        python = opts.get("python_executable") or os.environ.get("MS2_MET_APD_PYTHON") or sys.executable
        model = opts.get("model_zip", "~/peptdeep/pretrained_models/pretrained_models_v3.zip")
        cache = opts.get("cache_dir", str(Path(work) / "alphapeptdeep"))
        return cls(INSTRUMENTS[name], nce, os.path.expanduser(python),
                   Path(model).expanduser(), Path(cache).expanduser())

    def identity(self):
        return dict(source="alphapeptdeep", peptdeep=VERSION, model="generic",
                    weights_sha256=MODEL_SHA256, instrument=self.instrument, nce=self.nce,
                    fragmentation="HCD", channels=["b_z1", "b_z2", "y_z1", "y_z2"],
                    encoding="unimod_c4_m35_positive_charge_mask_v1")


def prediction_contract(config):
    """Feature semantics shared by extraction, training and scoring."""
    source = prediction_source(config)
    if source == "none":
        return {"source": source}
    if source == "alphapeptdeep":
        if config.getint("general", "feature_type", fallback=0) != 0:
            raise ValueError("AlphaPeptDeep requires feature_type=0")
        contract = PeptDeepSettings.from_config(config).identity()
    else:
        if not config.get("speclib", "speclib_dir", fallback="").strip():
            raise ValueError("source=ppred requires [speclib] speclib_dir")
        contract = {"source": source}
    contract.update(y1_policy=y1_policy(config),
                    pred_top_k=config.getint("speclib", "pred_top_k", fallback=6),
                    pred_signal_alpha=config.getfloat("speclib", "pred_signal_alpha", fallback=.2),
                    pred_presence_floor=config.getfloat("speclib", "pred_presence_floor", fallback=0.))
    return contract
