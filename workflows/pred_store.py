"""Peptide identity normalization + streaming peptide->prediction lookup.

Builds an in-memory {normalize_key -> predictions} store by scanning the
spectral library once and keeping only the wanted (identified) peptides.
See docs/specs/2026-06-08-speclib-predicted-intensity-features-design.md §4.1.
"""
import logging

logger = logging.getLogger(__name__)


def _as_pairs(mods):
    """Yield (pos:int, mod_id:int) from either (pos, mod_id) tuples or
    ModSite objects (with .pos / .mod_id)."""
    for m in mods:
        if hasattr(m, "pos") and hasattr(m, "mod_id"):
            yield int(m.pos), int(m.mod_id)
        else:
            pos, mid = m
            yield int(pos), int(mid)


def normalize_mods(mods) -> tuple:
    """Canonical, hashable, position-sorted modification tuple."""
    return tuple(sorted(_as_pairs(mods)))


def normalize_key(sequence, mods, charge) -> tuple:
    """Canonical peptide-variant key: (sequence, sorted-mods, int charge)."""
    return (sequence, normalize_mods(mods), int(charge))


def frag_key(ion_type, frag_pos, frag_charge) -> tuple:
    """Canonical fragment key shared by predicted and observed sides."""
    return (str(ion_type), int(frag_pos), int(frag_charge))


def frag_pos_for_ion(ion_type, ion_num, seq_len) -> int:
    """Map a pipeline b/y ion ordinal (1-based, as produced by
    PSMInfo.get_fragment_ions) to the library's 0-indexed cleavage-site index
    (FragIon.frag_pos, range 0..seq_len-2).

    b and y ions at the same cut share that site, but get_fragment_ions numbers
    y ions from the C-terminus, so the y direction is reversed:
      b_i  -> frag_pos = i - 1
      y_j  -> frag_pos = seq_len - j - 1   (b_i and y_{L-i} share a site)
    Getting this wrong silently compares different fragments — see
    docs/specs/2026-06-08-speclib-predicted-intensity-features-design.md §4.1.
    """
    if str(ion_type) == "b":
        return int(ion_num) - 1
    return int(seq_len) - int(ion_num) - 1


class PredStore:
    """In-memory {normalize_key -> {'frags': {frag_key: intensity},
    'pred_rt': float}} for the identified peptides only."""

    def __init__(self, wanted=()):
        self._d = {}
        self.wanted = set(wanted)

    @property
    def n_hit(self):
        return len(self._d)

    @property
    def n_miss(self):
        return len(self.wanted) - self.n_hit

    def put(self, key, record):
        if key not in self.wanted:
            raise ValueError(f"Unrequested precursor: {key}")
        self._d[key] = record

    def get(self, key):
        return self._d.get(key)


def _frag_map(frag_ions) -> dict:
    """Build {frag_key: intensity} from a list of FragIon (objects mode)."""
    out = {}
    for fi in frag_ions:
        out[frag_key(fi.ion_type, fi.frag_pos, fi.frag_charge)] = float(fi.intensity)
    return out


def _ppred_ids(lib):
    # The numeric IDs come from this library's modification.ini, not UniMod.
    supported = {"Carbamidomethyl[C]": ("C", 4), "Oxidation[M]": ("M", 35)}
    ids = {}
    for entry in lib.mods_by_id.values():
        mod = supported.get(entry.name)
        if mod is not None:
            if mod in ids:
                raise ValueError(f"Ambiguous pPred modification {entry.name}")
            ids[mod] = entry.mod_id
    return ids


def _library_sites(sequence, mods, ids):
    sites = []
    for pos, uid in mods:
        if not 0 <= pos < len(sequence):
            return None
        mid = ids.get((sequence[pos], uid))
        if mid is None:
            return None
        sites.append((pos + 1, mid))
    return tuple(sorted(sites))


def build_pred_store(lib, wanted_keys, decode_ms2: str = "objects", *,
                     mod_mapping="legacy") -> PredStore:
    """Scan `lib` once; keep predictions only for peptides in `wanted_keys`
    (a set of normalize_key tuples). Memory is O(hits)."""
    store = PredStore(wanted_keys)

    if mod_mapping not in {"legacy", "unimod"}:
        raise ValueError(f"Unknown pPred modification mapping {mod_mapping}")
    ids = _ppred_ids(lib) if mod_mapping == "unimod" else None
    want_by_id = {}
    unsupported = 0
    for key in store.wanted:
        seq, norm_mods, chg = key
        sites = norm_mods if ids is None else _library_sites(seq, norm_mods, ids)
        if sites is None:
            unsupported += 1
            continue
        want_by_id.setdefault((seq, sites), {})[chg] = key
    if unsupported:
        logger.warning("pPred: %d precursors have unsupported modification sites or IDs",
                       unsupported)

    for pep in lib.iter_peptides(decode_ms2=decode_ms2):
        pid = (pep.sequence, normalize_mods(pep.mods))
        charges = want_by_id.get(pid)
        if not charges:
            continue
        for chg, requested_key in charges.items():
            frags = pep.pred_ms2.get(chg)
            if frags is None:
                logger.debug("pred_store: %s matched but charge %s missing",
                             pid, chg)
                continue
            store.put(requested_key, {
                "frags": _frag_map(frags),
                "pred_rt": float(pep.pred_rt) if pep.pred_rt is not None else float("nan"),
            })

    logger.info("pred_store coverage: hit=%d miss=%d", store.n_hit, store.n_miss)
    return store
