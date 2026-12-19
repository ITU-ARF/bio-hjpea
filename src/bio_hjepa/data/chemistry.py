"""Chemical featurization (Morgan fingerprints), Bemis-Murcko scaffolds, and Tahoe dose parsing."""

from __future__ import annotations

import ast
import logging
from typing import Any, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_UNIT_TO_UM: dict[str, float] = {
    "pm": 1e-6,
    "nm": 1e-3,
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "mm": 1e3,
    "m": 1e6,
}

_RDKIT_CACHE: dict[str, Any] = {}


def _get_rdkit():
    if "chem" not in _RDKIT_CACHE:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        RDLogger.DisableLog("rdApp.*")
        try:
            from rdkit.Chem import rdFingerprintGenerator

            _RDKIT_CACHE["fp_gen_module"] = rdFingerprintGenerator
        except ImportError:
            _RDKIT_CACHE["fp_gen_module"] = None
        _RDKIT_CACHE["chem"] = Chem
        _RDKIT_CACHE["allchem"] = AllChem
        _RDKIT_CACHE["scaffold"] = MurckoScaffold
    return _RDKIT_CACHE


def smiles_to_morgan_fp(
    smiles: str | None,
    n_bits: int = 1024,
    radius: int = 2,
) -> tuple[np.ndarray, bool]:
    """Compute a binary float32 Morgan fingerprint from SMILES.

    Returns:
        (fp, is_valid): fp has shape (n_bits,), dtype float32.
    """
    fp = np.zeros(n_bits, dtype=np.float32)
    if smiles is None or not isinstance(smiles, str):
        return fp, False
    smi = smiles.strip()
    if not smi or smi.lower() in {"nan", "none", "null"}:
        return fp, False

    rk = _get_rdkit()
    mol = rk["chem"].MolFromSmiles(smi)
    if mol is None:
        return fp, False

    fp_gen_mod = rk["fp_gen_module"]
    if fp_gen_mod is not None:
        gen_key = (radius, n_bits)
        gen = _RDKIT_CACHE.get(gen_key)
        if gen is None:
            gen = fp_gen_mod.GetMorganGenerator(radius=radius, fpSize=n_bits)
            _RDKIT_CACHE[gen_key] = gen
        bv = gen.GetFingerprintAsNumPy(mol)
        return bv.astype(np.float32, copy=False), True

    bv = rk["allchem"].GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.float32)
    on_bits = list(bv.GetOnBits())
    if on_bits:
        arr[on_bits] = 1.0
    return arr, True


def smiles_to_scaffold(smiles: str | None, fallback_id: str) -> str:
    """Compute Bemis-Murcko scaffold SMILES; fall back to `fallback_id` if empty/invalid."""
    if smiles is None or not isinstance(smiles, str):
        return f"__NOSMI__{fallback_id}"
    smi = smiles.strip()
    if not smi or smi.lower() in {"nan", "none", "null"}:
        return f"__NOSMI__{fallback_id}"

    rk = _get_rdkit()
    mol = rk["chem"].MolFromSmiles(smi)
    if mol is None:
        return f"__BADSMI__{fallback_id}"

    try:
        scaf = rk["scaffold"].MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaf = ""
    if not scaf:
        return f"__ACYCLIC__{fallback_id}"
    return scaf


def featurize_drugs(
    drug_names: Sequence[str],
    smiles_map: Mapping[str, str | None],
    n_bits: int = 1024,
    radius: int = 2,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Compute Morgan fingerprints and Murcko scaffolds for a collection of drugs."""
    drug_to_fp: dict[str, np.ndarray] = {}
    drug_to_scaffold: dict[str, str] = {}
    n_invalid = 0

    for drug in sorted(set(drug_names)):
        smi = smiles_map.get(drug)
        fp, valid = smiles_to_morgan_fp(smi, n_bits=n_bits, radius=radius)
        if not valid:
            n_invalid += 1
        drug_to_fp[drug] = fp
        drug_to_scaffold[drug] = smiles_to_scaffold(smi, fallback_id=drug)

    if n_invalid > 0:
        logger.warning(
            "Chemical featurization: %d / %d drugs had missing or invalid SMILES "
            "(assigned zero fingerprints and drug-level fallback scaffolds).",
            n_invalid,
            len(drug_to_fp),
        )
    return drug_to_fp, drug_to_scaffold


def parse_drugname_drugconc(raw_val: Any) -> tuple[str | None, float | None, bool]:
    """Parse Tahoe-100M `drugname_drugconc` entries.

    Examples:
        "[('8-Hydroxyquinoline', 0.05, 'uM')]" -> ("8-Hydroxyquinoline", 0.05, True)
        "[('DMSO_TF', 0.0, 'uM')]" -> ("DMSO_TF", 0.0, True)
        [('DrugA', 100.0, 'nM')] -> ("DrugA", 0.1, True)

    Returns:
        (drug_name, dose_uM, is_single_agent)
    """
    if raw_val is None:
        return None, None, False

    parsed = raw_val
    if isinstance(raw_val, str):
        text = raw_val.strip()
        if not text:
            return None, None, False
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None, None, False

    if isinstance(parsed, np.ndarray):
        parsed = parsed.tolist()

    if not isinstance(parsed, (list, tuple)) or len(parsed) == 0:
        return None, None, False

    # Handle single tuple directly or list of tuples
    if len(parsed) == 3 and isinstance(parsed[0], str) and isinstance(parsed[2], str):
        entries = [parsed]
    else:
        entries = list(parsed)

    if len(entries) != 1:
        return None, None, False

    entry = entries[0]
    if not isinstance(entry, (list, tuple)) or len(entry) < 3:
        return None, None, False

    drug_name = str(entry[0]).strip()
    try:
        conc = float(entry[1])
    except (TypeError, ValueError):
        return drug_name, None, True

    unit = str(entry[2]).strip().lower()
    scale = _UNIT_TO_UM.get(unit)
    if scale is None:
        # Handle Unicode micro sign edge cases
        if unit in {"micro_m", "micromolar"}:
            scale = 1.0
        else:
            logger.warning("Unknown concentration unit %r for drug %r; treating as uM.", unit, drug_name)
            scale = 1.0

    dose_uM = conc * scale
    return drug_name, dose_uM, True
