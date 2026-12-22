"""Resolve the optional MS2 source without importing a prediction runtime."""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys

CHANNELS = (("b", 1), ("b", 2), ("y", 1), ("y", 2))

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


def ppred_mod_mapping(config):
    """Old INIs use the original lookup so frozen pPred models remain reproducible."""
    mode = config.get("speclib", "ppred_mod_mapping", fallback="legacy").strip().lower()
    if mode not in {"legacy", "unimod"}:
        raise ValueError("[speclib] ppred_mod_mapping must be legacy or unimod")
    return mode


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
                    fragmentation="HCD", channels=[f"{kind}_z{z}" for kind, z in CHANNELS],
                    encoding="unimod_c4_m35_positive_charge_mask_v1")


def prediction_options(config):
    """Read options only on active prediction paths, before slicing any peaks."""
    top_k = config.getint("speclib", "pred_top_k", fallback=6)
    alpha = config.getfloat("speclib", "pred_signal_alpha", fallback=.2)
    floor = config.getfloat("speclib", "pred_presence_floor", fallback=0.)
    if top_k <= 0:
        raise ValueError("[speclib] pred_top_k must be positive")
    for name, value in (("pred_signal_alpha", alpha), ("pred_presence_floor", floor)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"[speclib] {name} must be finite and non-negative")
    return dict(y1_policy=y1_policy(config), pred_top_k=top_k,
                pred_signal_alpha=alpha, pred_presence_floor=floor)


def extraction_settings(config):
    """Settings affecting observed evidence, independent of the raw MS2 cache."""
    from manager.data_manager import DataManager
    from spectrum.labeling import canonical_labeling_name, parse_heavy_type

    labeling = parse_heavy_type(config.get("general", "labeling", fallback="silac"))
    ppm = config.getfloat("general", "mass_tol_ppm", fallback=10.)
    cycles = config.getint("general", "xic_cycle_window", fallback=6)
    centroid, threshold = DataManager(config).get_centroid_params()
    if not math.isfinite(ppm) or ppm <= 0 or cycles < 0:
        raise ValueError("Invalid mass_tol_ppm or xic_cycle_window")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid centroid_rel_threshold")
    return dict(labeling=canonical_labeling_name(labeling), mass_tol_ppm=ppm,
                xic_cycle_window=cycles, centroid_enabled=centroid,
                centroid_rel_threshold=threshold)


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
        contract = {"source": source, "ppred_mod_mapping": ppred_mod_mapping(config)}
    contract.update(prediction_options(config), extraction=extraction_settings(config))
    return contract
