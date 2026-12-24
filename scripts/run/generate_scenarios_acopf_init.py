#!/usr/bin/env python
"""ACOPF/UQGrid-initialized scenario generation.

This script keeps the original generator independent of ExaJuGO while adding
ACOPF smoke, replay smoke, and mixed-source production ProbML dataset modes.
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

for _thread_env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_env_var, "1")

import numpy as np
from joblib import Parallel, delayed


_TIME_GRID_CONTRACT = "initialized_t0_exact_events_v1"
_HANDOFF_CORRECTNESS_VERSION = 2
_POWER_FLOW_VALIDATION_CONTRACT_DEFAULTS = {
    "enabled": False,
    "residual_tolerance": 1e-8,
    "generator_limit_tolerance": 1e-6,
    "voltage_min": None,
    "voltage_max": None,
    "branch_loading_max": None,
    "branch_limit_tolerance": 1e-5,
    "active_set_voltage_tolerance": 1e-6,
}


@dataclass(frozen=True)
class RawLoadRow:
    line_index: int
    parts: list[str]
    suffix: str


@dataclass(frozen=True)
class RawLoadSection:
    base_mva: float
    load_start: int
    load_end: int
    load_rows: list[RawLoadRow]


@dataclass(frozen=True)
class ParsedExaJuGOBasecase:
    bus_ids: np.ndarray
    bus_v_pu: np.ndarray
    bus_theta_deg: np.ndarray
    bus_bcs_mvar: np.ndarray
    load_bus_ids: np.ndarray
    p_load_mw: np.ndarray
    q_load_mvar: np.ndarray
    gen_bus_ids: np.ndarray
    gen_ids: list[str]
    p_gen_mw: np.ndarray
    q_gen_mvar: np.ndarray
    nonzero_gen_mask: np.ndarray


def _parse_base_mva(first_line: str) -> float:
    parts = first_line.split(",", maxsplit=2)
    if len(parts) < 2:
        raise ValueError(f"Could not parse base MVA from RAW first line: {first_line!r}")
    return float(parts[1].strip())


def _split_raw_row(line: str) -> tuple[list[str], str]:
    data, sep, comment = line.partition("/")
    suffix = f"{sep}{comment}" if sep else ""
    return [part.strip() for part in data.rstrip().split(",")], suffix


def _format_raw_row(parts: Sequence[str], suffix: str) -> str:
    return ", ".join(parts) + (f" {suffix}" if suffix else "")


def read_raw_load_section(raw_path: str | Path) -> RawLoadSection:
    """Read the PSS/E RAW load section and base MVA."""
    path = Path(raw_path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError(f"RAW file is empty: {path}")

    load_start = load_end = None
    for idx, line in enumerate(lines):
        upper = line.upper()
        if "BEGIN LOAD DATA" in upper:
            load_start = idx + 1
        elif "END OF LOAD DATA" in upper and load_start is not None:
            load_end = idx
            break

    if load_start is None or load_end is None:
        raise ValueError(f"Could not locate RAW load section in {path}")

    load_rows: list[RawLoadRow] = []
    for line_index in range(load_start, load_end):
        raw_line = lines[line_index]
        if not raw_line.strip():
            continue
        parts, suffix = _split_raw_row(raw_line)
        if len(parts) < 7:
            raise ValueError(f"Malformed load row in {path}: {raw_line!r}")
        load_rows.append(RawLoadRow(line_index=line_index, parts=parts, suffix=suffix))

    return RawLoadSection(
        base_mva=_parse_base_mva(lines[0]),
        load_start=load_start,
        load_end=load_end,
        load_rows=load_rows,
    )


def patch_raw_loads(
    raw_path: str | Path,
    output_path: str | Path,
    p_load_pu: Sequence[float],
    q_load_pu: Sequence[float],
) -> RawLoadSection:
    """Patch a RAW load section from UQGrid per-unit load vectors."""
    raw_path = Path(raw_path)
    output_path = Path(output_path)
    sections = read_raw_load_section(raw_path)
    p_load = np.asarray(p_load_pu, dtype=float).reshape(-1)
    q_load = np.asarray(q_load_pu, dtype=float).reshape(-1)
    if p_load.size != len(sections.load_rows) or q_load.size != len(sections.load_rows):
        raise ValueError(
            "Load vector length mismatch: "
            f"RAW rows={len(sections.load_rows)}, p_load={p_load.size}, q_load={q_load.size}"
        )

    lines = raw_path.read_text(encoding="utf-8", errors="replace").splitlines()
    patched = list(lines)
    for row, p_pu, q_pu in zip(sections.load_rows, p_load, q_load):
        parts = list(row.parts)
        parts[5] = f"{float(p_pu) * sections.base_mva:.6f}"
        parts[6] = f"{-float(q_pu) * sections.base_mva:.6f}"
        patched[row.line_index] = _format_raw_row(parts, row.suffix)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(patched) + "\n", encoding="utf-8")
    return sections


def _parse_raw_load_rows(raw_path: str | Path) -> list[tuple[int, float, float]]:
    rows = []
    for row in read_raw_load_section(raw_path).load_rows:
        rows.append((int(row.parts[0]), float(row.parts[5]), float(row.parts[6])))
    return rows


def _csv_row(line: str) -> list[str]:
    return next(csv.reader([line], skipinitialspace=True))


def _nonempty_section_rows(lines: Sequence[str], start: int, end: int) -> list[list[str]]:
    rows = []
    for raw_line in lines[start:end]:
        line = raw_line.strip()
        if line:
            rows.append(_csv_row(line))
    return rows


def parse_exajugo_basecase(
    path: str | Path,
    raw_path: str | Path | None = None,
) -> ParsedExaJuGOBasecase:
    """Parse ExaJuGO's sectioned Basecase_solution.txt output."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        bus_start = lines.index("--bus section")
        gen_start = lines.index("--generator section")
    except ValueError as exc:
        raise ValueError(f"{path} is missing a required ExaJuGO section") from exc

    try:
        load_start = lines.index("--load section")
    except ValueError:
        load_start = None

    bus_end = load_start if load_start is not None else gen_start
    bus_rows = _nonempty_section_rows(lines, bus_start + 2, bus_end)

    if load_start is None:
        if raw_path is None:
            raise ValueError(
                f"{path} does not contain a --load section; provide raw_path for fallback"
            )
        load_rows = _parse_raw_load_rows(raw_path)
    else:
        load_rows = [
            (int(row[0]), float(row[1]), float(row[2]))
            for row in _nonempty_section_rows(lines, load_start + 2, gen_start)
        ]

    gen_rows = _nonempty_section_rows(lines, gen_start + 2, len(lines))
    p_gen_mw = np.asarray([float(row[2]) for row in gen_rows], dtype=np.float64)
    q_gen_mvar = np.asarray([float(row[3]) for row in gen_rows], dtype=np.float64)
    nonzero_gen_mask = (np.abs(p_gen_mw) > 0.0) | (np.abs(q_gen_mvar) > 0.0)

    return ParsedExaJuGOBasecase(
        bus_ids=np.asarray([int(row[0]) for row in bus_rows], dtype=np.int64),
        bus_v_pu=np.asarray([float(row[1]) for row in bus_rows], dtype=np.float64),
        bus_theta_deg=np.asarray([float(row[2]) for row in bus_rows], dtype=np.float64),
        bus_bcs_mvar=np.asarray([float(row[3]) for row in bus_rows], dtype=np.float64),
        load_bus_ids=np.asarray([int(row[0]) for row in load_rows], dtype=np.int64),
        p_load_mw=np.asarray([float(row[1]) for row in load_rows], dtype=np.float64),
        q_load_mvar=np.asarray([float(row[2]) for row in load_rows], dtype=np.float64),
        gen_bus_ids=np.asarray([int(row[0]) for row in gen_rows], dtype=np.int64),
        gen_ids=[normalize_unit_id(row[1]) for row in gen_rows],
        p_gen_mw=p_gen_mw,
        q_gen_mvar=q_gen_mvar,
        nonzero_gen_mask=nonzero_gen_mask,
    )


def normalize_unit_id(value: Any) -> str:
    return str(value).strip().strip("'").strip()


def _compare_sequence(label: str, parsed: Sequence[Any], uqgrid: Sequence[Any]) -> None:
    if len(parsed) != len(uqgrid):
        raise RuntimeError(f"{label} count mismatch: parsed={len(parsed)} uqgrid={len(uqgrid)}")
    for idx, (lhs, rhs) in enumerate(zip(parsed, uqgrid)):
        if lhs != rhs:
            raise RuntimeError(f"{label} mismatch at position {idx}: parsed={lhs} uqgrid={rhs}")


def apply_exajugo_solution_to_psys(psys: Any, parsed: ParsedExaJuGOBasecase) -> dict[str, Any]:
    """Apply a parsed ExaJuGO basecase to a fresh UQGrid power-system object."""
    if any(not hasattr(shunt, "is_switched") for shunt in getattr(psys, "shunts", [])):
        raise RuntimeError(
            "Missing shunt provenance. Use the updated UQGrid package and "
            "ACOPF generator from the same checkout."
        )
    load_bus_ids = parsed.load_bus_ids.astype(int).tolist()
    uqgrid_load_bus_ids = [int(load.bus) + 1 for load in psys.loads]
    _compare_sequence("load ordering", load_bus_ids, uqgrid_load_bus_ids)

    active_gen_bus_ids = parsed.gen_bus_ids[parsed.nonzero_gen_mask].astype(int).tolist()
    active_gen_ids = [
        normalize_unit_id(gen_id)
        for gen_id, keep in zip(parsed.gen_ids, parsed.nonzero_gen_mask)
        if keep
    ]
    parsed_gen_pairs = list(zip(active_gen_bus_ids, active_gen_ids))
    uqgrid_gen_pairs = [
        (int(gen.bus) + 1, normalize_unit_id(getattr(gen, "idx", "")))
        for gen in psys.gens
    ]
    _compare_sequence("generator ordering", parsed_gen_pairs, uqgrid_gen_pairs)

    base_mva = float(psys.basemva)
    p_load = parsed.p_load_mw / base_mva
    q_load = -parsed.q_load_mvar / base_mva
    p_gen = parsed.p_gen_mw[parsed.nonzero_gen_mask] / base_mva
    q_gen = parsed.q_gen_mvar[parsed.nonzero_gen_mask] / base_mva
    psys.set_load_pq(p_load, q_load)
    psys.set_gen_pq(p_gen, q_gen)

    switched_bsh = np.zeros(int(psys.nbuses), dtype=np.float64)
    for shunt in getattr(psys, "shunts", []):
        if shunt.is_switched:
            switched_bsh[int(shunt.bus)] += float(shunt.bsh)

    adjusted_shunts = 0
    for ext_bus, bcs_mvar in zip(parsed.bus_ids, parsed.bus_bcs_mvar):
        bus_int = psys.ext2int[int(ext_bus)]
        desired_bsh = float(bcs_mvar) / base_mva
        delta_bsh = desired_bsh - switched_bsh[bus_int]
        if abs(delta_bsh) <= 1e-10:
            continue
        psys.add_shunt(bus_int, 0.0, delta_bsh * base_mva, is_switched=True)
        switched_bsh[bus_int] += delta_bsh
        adjusted_shunts += 1

    for ext_bus, vm_pu, theta_deg in zip(
        parsed.bus_ids,
        parsed.bus_v_pu,
        parsed.bus_theta_deg,
    ):
        bus_int = psys.ext2int[int(ext_bus)]
        psys.buses[bus_int].v0m = float(vm_pu)
        psys.buses[bus_int].v0a = float(np.deg2rad(float(theta_deg)))

    return {
        "base_mva": base_mva,
        "num_loads": len(uqgrid_load_bus_ids),
        "num_generators": len(uqgrid_gen_pairs),
        "num_exajugo_generators": int(parsed.gen_bus_ids.size),
        "num_active_exajugo_generators": int(np.count_nonzero(parsed.nonzero_gen_mask)),
        "adjusted_shunts": adjusted_shunts,
        "load_order_checked": True,
        "generator_order_checked": True,
    }


def select_generator_delta_indices(
    state_metadata: Mapping[str, Mapping[str, Any]],
    *,
    model_name: str = "GenGENROU",
    state_name: str = "delta",
) -> list[int]:
    """Select generator rotor-angle state indices from UQGrid state metadata."""
    indices = [
        int(idx)
        for idx, meta in state_metadata.items()
        if meta.get("model") == model_name and meta.get("state_name") == state_name
    ]
    if not indices:
        raise RuntimeError(
            f"No states matched model={model_name!r} and state_name={state_name!r}"
        )
    return indices


def compute_tsi_time_series(delta_history: np.ndarray) -> np.ndarray:
    deltas = np.asarray(delta_history, dtype=np.float64)
    if deltas.ndim != 2:
        raise ValueError(f"delta_history must be 2D, got shape {deltas.shape}")
    if deltas.shape[0] < 1 or deltas.shape[1] < 1:
        raise ValueError("delta_history must contain at least one generator and one time step")
    spread = np.nanmax(deltas, axis=0) - np.nanmin(deltas, axis=0)
    return (2.0 * np.pi - spread) / (2.0 * np.pi + spread) * 100.0


def extract_tsi_scalar(tsi_time_series: np.ndarray, mode: str = "final") -> float:
    tsi = np.asarray(tsi_time_series, dtype=np.float64).reshape(-1)
    if tsi.size == 0:
        raise ValueError("tsi_time_series must be non-empty")
    if mode == "final":
        return float(tsi[-1])
    if mode == "min":
        return float(np.nanmin(tsi))
    raise ValueError(f"Unsupported tsi mode {mode!r}; expected 'final' or 'min'")


def compute_tsi_final_min_from_history(
    history: np.ndarray,
    delta_state_indices: Sequence[int],
) -> tuple[float, float, np.ndarray]:
    H = np.asarray(history, dtype=np.float64)
    idx = np.asarray(delta_state_indices, dtype=np.int64)
    if H.ndim != 2:
        raise ValueError(f"history must be 2D, got shape {H.shape}")
    if idx.size == 0:
        raise ValueError("delta_state_indices must be non-empty")
    tsi_t = compute_tsi_time_series(H[idx, :])
    return extract_tsi_scalar(tsi_t, "final"), extract_tsi_scalar(tsi_t, "min"), tsi_t


def build_acopf_probml_x(parsed: ParsedExaJuGOBasecase, base_mva: float) -> np.ndarray:
    """Build one ProbML input row from the ACOPF operating point."""
    scale = float(base_mva)
    pg = parsed.p_gen_mw[parsed.nonzero_gen_mask] / scale
    qg = parsed.q_gen_mvar[parsed.nonzero_gen_mask] / scale
    pl = parsed.p_load_mw / scale
    ql = -parsed.q_load_mvar / scale
    return np.stack([np.concatenate([pg, pl]), np.concatenate([qg, ql])], axis=0)


def build_uqgrid_probml_x(operating_point: Mapping[str, Any]) -> np.ndarray:
    """Build one ProbML input row from a PF-screened UQGrid operating point."""
    pg = np.asarray(operating_point["p_gen_scaled"], dtype=float).reshape(-1)
    qg = np.asarray(operating_point["q_gen_scaled"], dtype=float).reshape(-1)
    pl = np.asarray(operating_point["p_load_scaled"], dtype=float).reshape(-1)
    ql = np.asarray(operating_point["q_load_scaled"], dtype=float).reshape(-1)
    return np.stack([np.concatenate([pg, pl]), np.concatenate([qg, ql])], axis=0)


def _normalize_power_flow_validation_contract(
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    values = {} if config is None else config
    if not isinstance(values, Mapping):
        raise ValueError("power_flow_validation contract must be a mapping")

    normalized = dict(_POWER_FLOW_VALIDATION_CONTRACT_DEFAULTS)
    normalized.update(values)
    for key in (
        "residual_tolerance",
        "generator_limit_tolerance",
        "branch_limit_tolerance",
        "active_set_voltage_tolerance",
    ):
        normalized[key] = float(normalized[key])
    for key in ("voltage_min", "voltage_max", "branch_loading_max"):
        value = normalized[key]
        normalized[key] = None if value is None else float(value)
    normalized["enabled"] = bool(normalized["enabled"])
    return {
        key: normalized[key]
        for key in _POWER_FLOW_VALIDATION_CONTRACT_DEFAULTS
    }


def _normalize_integration_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    if contract.get("arkimex"):
        raise ValueError("Cannot resume an ARKIMEX run. Use a new output directory.")
    required = {
        "time_grid_contract",
        "method",
        "petsc",
        "dt",
        "steps",
        "tend",
        "ton",
        "toff",
    }
    missing = sorted(required.difference(contract))
    if missing:
        raise ValueError(f"Integration contract is missing keys: {missing}")
    max_q_limit_iterations = contract.get("max_q_limit_iterations")
    return {
        "time_grid_contract": str(contract["time_grid_contract"]),
        "method": str(contract["method"]),
        "petsc": bool(contract["petsc"]),
        "dt": float(contract["dt"]),
        "steps": int(contract["steps"]),
        "tend": float(contract["tend"]),
        "ton": float(contract["ton"]),
        "toff": float(contract["toff"]),
        "enforce_q_limits": bool(contract.get("enforce_q_limits", True)),
        "q_limit_tolerance": float(contract.get("q_limit_tolerance", 1e-8)),
        "max_q_limit_iterations": (
            None
            if max_q_limit_iterations is None
            else int(max_q_limit_iterations)
        ),
        "power_flow_validation": _normalize_power_flow_validation_contract(
            contract.get("power_flow_validation")
        ),
        "enforce_dynamic_limits": bool(
            contract.get("enforce_dynamic_limits", False)
        ),
        "dynamic_limit_tolerance": float(
            contract.get("dynamic_limit_tolerance", 1e-8)
        ),
        "dynamic_limit_release_tolerance": float(
            contract.get("dynamic_limit_release_tolerance", 1e-10)
        ),
        "max_dynamic_limit_iterations": int(
            contract.get("max_dynamic_limit_iterations", 20)
        ),
    }


def _integration_contract_from_npz(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    if "meta" not in payload:
        return None
    values = np.asarray(payload["meta"], dtype=object).reshape(-1)
    if not values.size or not isinstance(values[0], Mapping):
        return None
    contract = values[0].get("integration_contract")
    if not isinstance(contract, Mapping):
        return None
    return _normalize_integration_contract(contract)


def _assert_integration_contract_matches(
    actual: Mapping[str, Any] | None,
    expected: Mapping[str, Any],
    *,
    source: str,
) -> dict[str, Any]:
    normalized_expected = _normalize_integration_contract(expected)
    if actual is None:
        raise ValueError(
            f"{source} has no normalized integration contract. It was created before "
            "the corrected time-grid convention; use a new output directory or basename."
        )
    normalized_actual = _normalize_integration_contract(actual)
    mismatches = []

    def compare_values(actual_value, expected_value, path):
        if isinstance(expected_value, Mapping):
            for key, nested_expected in expected_value.items():
                compare_values(
                    actual_value[key],
                    nested_expected,
                    f"{path}.{key}" if path else key,
                )
            return
        if actual_value is None or expected_value is None:
            matches = actual_value is expected_value
        elif isinstance(expected_value, float):
            matches = bool(
                np.isclose(actual_value, expected_value, rtol=0.0, atol=1e-15)
            )
        else:
            matches = actual_value == expected_value
        if not matches:
            mismatches.append(
                f"{path}={actual_value!r} (requested {expected_value!r})"
            )

    compare_values(normalized_actual, normalized_expected, "")
    if mismatches:
        raise ValueError(
            f"{source} integration contract does not match this run: "
            + "; ".join(mismatches)
        )
    return normalized_actual


def _probml_meta(
    n_gen: int,
    n_load: int,
    tsi_mode: str,
    integration_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if tsi_mode not in {"final", "min"}:
        raise ValueError("tsi_mode must be 'final' or 'min'")
    meaning = (
        "TSI at last time step for each (fault_location, fault_impedance)"
        if tsi_mode == "final"
        else "Minimum TSI across all time steps for each (fault_location, fault_impedance)"
    )
    meta = {
        "inputs": "full_per_unit",
        "channels": ["P", "Q"],
        "unit_axis_order": "generators_then_loads",
        "Ngen": int(n_gen),
        "Nload": int(n_load),
        "require_complete_grid": True,
        "concat_generators_and_loads": True,
        "return_X_flat": True,
        "tsi_mode": tsi_mode,
        "meaning_Y": meaning,
        "axes_Y": {"axis0": "fault_location", "axis1": "fault_impedance"},
        "source": "uqgrid_acopf_initialized",
    }
    if integration_contract is not None:
        meta["integration_contract"] = _normalize_integration_contract(
            integration_contract
        )
    return meta


def _load_npz_dict(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def _atomic_save_npz(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npz":
        tmp_path = path.with_suffix(".tmp.npz")
    else:
        tmp_path = path.with_name(f"{path.name}.tmp.npz")
    np.savez_compressed(tmp_path, **payload)
    os.replace(tmp_path, path)


def _validate_probml_shapes(
    X: np.ndarray,
    Y: np.ndarray,
    sample_idx: np.ndarray,
    fault_locations: np.ndarray,
    fault_impedances: np.ndarray,
    scenario_ids: np.ndarray,
    initialization_source: np.ndarray | None = None,
    acopf_feasible: np.ndarray | None = None,
) -> None:
    if X.ndim != 3 or X.shape[1] != 2:
        raise ValueError(f"X must have shape (N, 2, units), got {X.shape}")
    if Y.shape != (X.shape[0], fault_locations.size, fault_impedances.size):
        raise ValueError(
            "Y shape must be (N, len(fault_locations), len(fault_impedances)); "
            f"got {Y.shape}"
        )
    if scenario_ids.shape != Y.shape:
        raise ValueError(f"scenario_ids shape must match Y shape; got {scenario_ids.shape}")
    if sample_idx.shape != (X.shape[0],):
        raise ValueError(f"sample_idx must have shape (N,), got {sample_idx.shape}")
    if initialization_source is not None and initialization_source.shape != (X.shape[0],):
        raise ValueError(
            "initialization_source must have shape "
            f"({X.shape[0]},), got {initialization_source.shape}"
        )
    if acopf_feasible is not None and acopf_feasible.shape != (X.shape[0],):
        raise ValueError(
            f"acopf_feasible must have shape ({X.shape[0]},), got {acopf_feasible.shape}"
        )


def _existing_row_labels(existing: Mapping[str, Any], row_count: int) -> tuple[np.ndarray, np.ndarray]:
    if "initialization_source" in existing:
        source = np.asarray(existing["initialization_source"], dtype=object)
        if source.shape != (row_count,):
            raise ValueError(
                "Existing initialization_source row count does not match X/Y rows"
            )
    else:
        source = np.full(row_count, "acopf", dtype=object)

    if "acopf_feasible" in existing:
        feasible = np.asarray(existing["acopf_feasible"], dtype=bool)
        if feasible.shape != (row_count,):
            raise ValueError("Existing acopf_feasible row count does not match X/Y rows")
    else:
        feasible = np.ones(row_count, dtype=bool)

    return source, feasible


def parse_probability(value: Any, *, default: float = 1.0) -> float:
    if value is None:
        prob = float(default)
    else:
        prob = float(value)
    if prob < 0.0 or prob > 1.0:
        raise ValueError("acopf_probability must be between 0 and 1")
    return prob


def select_initialization_source(
    sample_idx: int,
    *,
    acopf_probability: float,
    source_seed: int = 1234,
) -> str:
    probability = parse_probability(acopf_probability)
    if probability <= 0.0:
        return "uqgrid_pf"
    if probability >= 1.0:
        return "acopf"
    seed = np.random.SeedSequence([int(source_seed), int(sample_idx)])
    rng = np.random.default_rng(seed)
    return "acopf" if float(rng.random()) < probability else "uqgrid_pf"


def _acopf_draw(source_seed: int, sample_idx: int, accepted_acopf_count: int) -> dict[str, Any]:
    """One random final slot per five retained ACOPF rows, independent of retries."""
    block, slot = divmod(accepted_acopf_count, 5)
    # Separate random streams for source choice, final placement and Ipopt sampling.
    final_slot = np.random.default_rng([source_seed, block, 1]).integers(5)
    seed = np.random.SeedSequence([source_seed, sample_idx, 2]).generate_state(1)[0]
    return {
        "iteration_mode": "final" if slot == final_slot else "intermediate",
        "iteration_seed": int(seed),
    }


def append_probml_dataset_row(
    out_path: str | Path,
    *,
    X_row: np.ndarray,
    Y_row: np.ndarray,
    sample_idx: int,
    fault_locations: Sequence[int],
    fault_impedances: Sequence[float],
    scenario_ids_row: np.ndarray,
    n_gen: int,
    n_load: int,
    tsi_mode: str,
    initialization_source: str = "acopf",
    acopf_feasible: bool = True,
    integration_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one accepted operating-point row to a ProbML NPZ dataset."""
    out_path = Path(out_path)
    X_new = np.asarray(X_row, dtype=np.float64)
    Y_new = np.asarray(Y_row, dtype=np.float64)
    fault_locations_arr = np.asarray(fault_locations, dtype=np.int64)
    fault_impedances_arr = np.asarray(fault_impedances, dtype=np.float64)
    scenario_ids_new = np.asarray(scenario_ids_row, dtype=object)

    expected_y_shape = (fault_locations_arr.size, fault_impedances_arr.size)
    if X_new.shape != (2, int(n_gen) + int(n_load)):
        raise ValueError(
            f"X_row must have shape (2, {int(n_gen) + int(n_load)}), got {X_new.shape}"
        )
    if Y_new.shape != expected_y_shape:
        raise ValueError(f"Y_row must have shape {expected_y_shape}, got {Y_new.shape}")
    if scenario_ids_new.shape != expected_y_shape:
        raise ValueError(
            f"scenario_ids_row must have shape {expected_y_shape}, got {scenario_ids_new.shape}"
        )

    if out_path.exists():
        existing = _load_npz_dict(out_path)
        required = {
            "X",
            "X_flat",
            "Y",
            "sample_idx",
            "fault_locations",
            "fault_impedances",
            "scenario_ids",
            "meta",
        }
        missing = required.difference(existing)
        if missing:
            raise ValueError(f"Existing NPZ is missing keys: {sorted(missing)}")
        if integration_contract is not None:
            _assert_integration_contract_matches(
                _integration_contract_from_npz(existing),
                integration_contract,
                source=str(out_path),
            )
        if existing["X"].shape[2] != X_new.shape[1]:
            raise ValueError(
                "Existing NPZ feature width does not match requested append: "
                f"{existing['X'].shape[2]} != {X_new.shape[1]}"
            )
        if not np.array_equal(existing["fault_locations"], fault_locations_arr):
            raise ValueError("Existing fault_locations do not match requested append")
        if not np.allclose(existing["fault_impedances"], fault_impedances_arr):
            raise ValueError("Existing fault_impedances do not match requested append")
        X = np.concatenate([existing["X"], X_new[np.newaxis, :, :]], axis=0)
        Y = np.concatenate([existing["Y"], Y_new[np.newaxis, :, :]], axis=0)
        sample_idx_arr = np.concatenate(
            [np.asarray(existing["sample_idx"], dtype=np.int64), np.asarray([sample_idx])]
        )
        scenario_ids = np.concatenate(
            [existing["scenario_ids"], scenario_ids_new[np.newaxis, :, :]], axis=0
        )
        existing_source, existing_feasible = _existing_row_labels(existing, existing["X"].shape[0])
        initialization_source_arr = np.concatenate(
            [existing_source, np.asarray([str(initialization_source)], dtype=object)]
        )
        acopf_feasible_arr = np.concatenate(
            [existing_feasible, np.asarray([bool(acopf_feasible)], dtype=bool)]
        )
    else:
        X = X_new[np.newaxis, :, :]
        Y = Y_new[np.newaxis, :, :]
        sample_idx_arr = np.asarray([sample_idx], dtype=np.int64)
        scenario_ids = scenario_ids_new[np.newaxis, :, :]
        initialization_source_arr = np.asarray([str(initialization_source)], dtype=object)
        acopf_feasible_arr = np.asarray([bool(acopf_feasible)], dtype=bool)

    _validate_probml_shapes(
        X,
        Y,
        sample_idx_arr,
        fault_locations_arr,
        fault_impedances_arr,
        scenario_ids,
        initialization_source_arr,
        acopf_feasible_arr,
    )
    payload = {
        "X": X,
        "X_flat": X.reshape(X.shape[0], 2 * X.shape[2]),
        "Y": Y,
        "sample_idx": sample_idx_arr,
        "fault_locations": fault_locations_arr,
        "fault_impedances": fault_impedances_arr,
        "scenario_ids": scenario_ids,
        "initialization_source": initialization_source_arr,
        "acopf_feasible": acopf_feasible_arr,
        "meta": np.asarray(
            [
                _probml_meta(
                    n_gen,
                    n_load,
                    tsi_mode,
                    integration_contract=integration_contract,
                )
            ],
            dtype=object,
        ),
    }
    _atomic_save_npz(out_path, payload)
    return payload


def validate_probml_resume_pair(
    final_path: str | Path,
    min_path: str | Path,
    *,
    expected_integration_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate final/min ProbML files agree before resuming generation."""
    final_path = Path(final_path)
    min_path = Path(min_path)
    if not final_path.exists() and not min_path.exists():
        return {"accepted_count": 0, "next_sample_idx": 0}
    if final_path.exists() != min_path.exists():
        raise ValueError("final and min NPZ files must both exist to resume")

    final = _load_npz_dict(final_path)
    min_data = _load_npz_dict(min_path)
    for key in ["X", "X_flat", "Y", "sample_idx", "fault_locations", "fault_impedances", "scenario_ids"]:
        if key not in final or key not in min_data:
            raise ValueError(f"Missing required resume key {key!r}")

    if final["Y"].shape[0] != min_data["Y"].shape[0]:
        raise ValueError("final/min NPZ row counts disagree")
    for key in ["X", "X_flat", "sample_idx", "fault_locations", "scenario_ids"]:
        if not np.array_equal(final[key], min_data[key]):
            raise ValueError(f"final/min NPZ key {key!r} disagrees")
    if not np.allclose(final["fault_impedances"], min_data["fault_impedances"]):
        raise ValueError("final/min NPZ fault_impedances disagree")

    for optional_key in ["initialization_source", "acopf_feasible"]:
        final_has = optional_key in final
        min_has = optional_key in min_data
        if final_has != min_has:
            raise ValueError(f"final/min NPZ key {optional_key!r} disagrees")
        if final_has and not np.array_equal(final[optional_key], min_data[optional_key]):
            raise ValueError(f"final/min NPZ key {optional_key!r} disagrees")

    final_contract = _integration_contract_from_npz(final)
    min_contract = _integration_contract_from_npz(min_data)
    if (final_contract is None) != (min_contract is None):
        raise ValueError("final/min NPZ integration contracts disagree")
    if final_contract is not None and min_contract is not None:
        _assert_integration_contract_matches(
            min_contract,
            final_contract,
            source="minimum NPZ",
        )
    if expected_integration_contract is not None:
        final_contract = _assert_integration_contract_matches(
            final_contract,
            expected_integration_contract,
            source="existing final/min NPZ files",
        )

    accepted_count = int(final["Y"].shape[0])
    sample_idx = np.asarray(final["sample_idx"], dtype=np.int64)
    next_sample_idx = int(np.max(sample_idx) + 1) if sample_idx.size else 0
    return {
        "accepted_count": accepted_count,
        "next_sample_idx": next_sample_idx,
        "integration_contract": final_contract,
    }


@dataclass(frozen=True)
class AcopfInitializationConfig:
    julia: str
    exajugo_root: Path | None
    base_raw: Path | None
    base_rop: Path | None
    acopf_timeout_s: float = 300.0
    acopf_probability: float = 1.0
    source_seed: int = 1234
    slack_redistribution_cap_mw: float = 3.0

    def __post_init__(self):
        if not np.isfinite(self.slack_redistribution_cap_mw) or self.slack_redistribution_cap_mw < 0:
            raise ValueError("slack_redistribution_cap_mw must be finite and nonnegative")


@dataclass(frozen=True)
class FaultReplayTask:
    sample_idx: int
    operating_point_id: str
    accepted_operating_point_index: int
    fault_location: int
    fault_impedance: float
    fault_location_index: int
    fault_impedance_index: int
    scenario_id: str


@dataclass(frozen=True)
class PreflightCheck:
    label: str
    status: str
    message: str
    fix: str | None = None


def _preflight_ok(label: str, message: str) -> PreflightCheck:
    return PreflightCheck(label=label, status="ok", message=message)


def _preflight_skip(label: str, message: str) -> PreflightCheck:
    return PreflightCheck(label=label, status="skip", message=message)


def _preflight_fail(label: str, message: str, fix: str) -> PreflightCheck:
    return PreflightCheck(label=label, status="fail", message=message, fix=fix)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(val) for val in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n")
    os.replace(tmp_path, path)


def _write_jsonl(path: str | Path, records: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(_json_safe(record), sort_keys=True) + "\n" for record in records)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _get_optional_attr(obj: Any, name: str, default: Any = None) -> Any:
    return getattr(obj, name, default)


def _text_payload(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _pick_setting(
    args: Any,
    config_section: Mapping[str, Any],
    env: Mapping[str, str],
    *,
    arg_name: str,
    config_name: str,
    env_name: str | None = None,
    default: Any = None,
) -> Any:
    for source in (
        _get_optional_attr(args, arg_name),
        config_section.get(config_name),
        env.get(env_name) if env_name else None,
        default,
    ):
        if source is not None and str(source) != "":
            return source
    return None


def resolve_acopf_initialization_config(
    args: Any,
    config: Mapping[str, Any],
    env: Mapping[str, str] | None = None,
    *,
    require_paths: bool = True,
) -> AcopfInitializationConfig:
    """Resolve ACOPF paths from CLI, config, then environment variables."""
    env = env if env is not None else os.environ
    section = config.get("acopf_initialization", {}) or {}

    julia = _pick_setting(
        args,
        section,
        env,
        arg_name="julia",
        config_name="julia",
        env_name="JULIA",
        default="julia",
    )
    exajugo_root = _pick_setting(
        args,
        section,
        env,
        arg_name="exajugo_root",
        config_name="exajugo_root",
        env_name="EXAJUGO_ROOT",
    )
    base_raw = _pick_setting(
        args,
        section,
        env,
        arg_name="exajugo_base_raw",
        config_name="base_raw",
        env_name="EXAJUGO_BASE_RAW",
    )
    base_rop = _pick_setting(
        args,
        section,
        env,
        arg_name="exajugo_base_rop",
        config_name="base_rop",
        env_name="EXAJUGO_BASE_ROP",
    )
    timeout = _pick_setting(
        args,
        section,
        env,
        arg_name="acopf_timeout_s",
        config_name="acopf_timeout_s",
        default=300.0,
    )
    acopf_probability = _pick_setting(
        args,
        section,
        env,
        arg_name="acopf_probability",
        config_name="acopf_probability",
        default=1.0,
    )
    source_seed = _pick_setting(
        args,
        section,
        env,
        arg_name="source_seed",
        config_name="source_seed",
        default=1234,
    )

    missing = [
        name
        for name, value in {
            "exajugo_root": exajugo_root,
            "exajugo_base_raw": base_raw,
            "exajugo_base_rop": base_rop,
        }.items()
        if value is None
    ]
    if missing and require_paths:
        raise ValueError(
            "Missing ACOPF path setting(s): "
            + ", ".join(missing)
            + ". Provide CLI options, acopf_initialization config, or environment variables."
        )

    return AcopfInitializationConfig(
        julia=str(julia),
        exajugo_root=None if exajugo_root is None else Path(exajugo_root).expanduser(),
        base_raw=None if base_raw is None else Path(base_raw).expanduser(),
        base_rop=None if base_rop is None else Path(base_rop).expanduser(),
        acopf_timeout_s=float(timeout),
        acopf_probability=parse_probability(acopf_probability),
        slack_redistribution_cap_mw=float(_pick_setting(
            args, section, env,
            arg_name="slack_redistribution_cap_mw",
            config_name="slack_redistribution_cap_mw",
            default=3.0,
        )),
        source_seed=int(source_seed),
    )


def _load_json_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).expanduser().open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _script_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _installed_uqgrid_root() -> Path | None:
    try:
        import uqgrid  # type: ignore
    except Exception:
        return None
    package_file = getattr(uqgrid, "__file__", None)
    if not package_file:
        return None
    return Path(package_file).resolve().parent.parent


def _resolve_model_path(
    value: str | Path,
    *,
    config_path: str | Path,
    uqgrid_root: str | Path | None = None,
) -> Path:
    """Resolve model paths from config, cwd, configured UQGrid root, or install root."""
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [Path.cwd() / path]

    if not path.is_absolute():
        config_dir = Path(config_path).expanduser().resolve().parent
        candidates.append(config_dir / path)
        if uqgrid_root:
            candidates.append(Path(uqgrid_root).expanduser() / path)
        env_root = os.environ.get("UQGRID_ROOT")
        if env_root:
            candidates.append(Path(env_root).expanduser() / path)
        installed_root = _installed_uqgrid_root()
        if installed_root is not None:
            candidates.append(installed_root / path)
        candidates.append(_script_repo_root() / path)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    checked = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Could not resolve model path {value!r}; checked: {checked}")


def _preflight_path_check(
    label: str,
    path: str | Path | None,
    *,
    kind: str = "file",
    fix: str,
) -> PreflightCheck:
    if path is None or str(path) == "":
        return _preflight_fail(label, "missing", fix)
    expanded = Path(path).expanduser()
    if kind == "dir":
        if expanded.is_dir():
            return _preflight_ok(label, str(expanded.resolve()))
        return _preflight_fail(label, f"missing directory: {expanded}", fix)
    if expanded.is_file():
        return _preflight_ok(label, str(expanded.resolve()))
    return _preflight_fail(label, f"missing file: {expanded}", fix)


def _preflight_executable_check(
    label: str,
    executable: str | None,
    *,
    which_func: Callable[[str], str | None] = shutil.which,
    fix: str,
) -> PreflightCheck:
    if executable is None or str(executable).strip() == "":
        return _preflight_fail(label, "missing", fix)
    executable_text = str(executable)
    executable_path = Path(executable_text).expanduser()
    path_like = executable_path.is_absolute() or os.sep in executable_text
    if os.altsep:
        path_like = path_like or os.altsep in executable_text
    if path_like:
        if executable_path.is_file() and os.access(executable_path, os.X_OK):
            return _preflight_ok(label, str(executable_path.resolve()))
        if executable_path.exists():
            return _preflight_fail(label, f"not executable: {executable_path}", fix)
        return _preflight_fail(label, f"missing executable: {executable_path}", fix)

    resolved = which_func(executable_text)
    if resolved:
        return _preflight_ok(label, resolved)
    return _preflight_fail(label, f"not found on PATH: {executable_text}", fix)


def _preflight_import_check(
    label: str,
    module_name: str,
    *,
    import_func: Callable[[str], Any] = importlib.import_module,
    import_module: bool = True,
    fix: str,
) -> PreflightCheck:
    if not import_module:
        try:
            spec = importlib.util.find_spec(module_name)
        except Exception as exc:
            return _preflight_fail(label, f"module lookup failed: {type(exc).__name__}: {exc}", fix)
        if spec is None:
            return _preflight_fail(label, "module not found", fix)
        return _preflight_ok(label, "available")

    try:
        module = import_func(module_name)
    except Exception as exc:
        return _preflight_fail(label, f"import failed: {type(exc).__name__}: {exc}", fix)
    version = getattr(module, "__version__", None)
    message = "available" if version is None else f"available ({version})"
    return _preflight_ok(label, message)


def _preflight_model_path_check(
    label: str,
    config: Mapping[str, Any],
    key: str,
    *,
    config_path: str | Path,
    uqgrid_root: str | Path | None,
) -> PreflightCheck:
    model_cfg = config.get("model", {}) or {}
    value = model_cfg.get(key)
    fix = (
        f"Set model.{key} to an existing file, pass --uqgrid-root, "
        "or set UQGRID_ROOT so relative model paths can be resolved."
    )
    if value is None or str(value) == "":
        return _preflight_fail(label, f"missing config model.{key}", fix)
    try:
        resolved = _resolve_model_path(value, config_path=config_path, uqgrid_root=uqgrid_root)
    except Exception as exc:
        return _preflight_fail(label, str(exc), fix)
    return _preflight_ok(label, str(resolved))


def collect_startup_preflight_checks(
    *,
    config_path: str | Path,
    config: Mapping[str, Any],
    args: Any,
    acopf_config: AcopfInitializationConfig,
    require_acopf_paths: bool,
    dynamic_replay: bool,
    import_func: Callable[[str], Any] = importlib.import_module,
    which_func: Callable[[str], str | None] = shutil.which,
) -> list[PreflightCheck]:
    """Collect lightweight startup checks without running PF, ACOPF, or replay."""
    checks: list[PreflightCheck] = [
        _preflight_ok("Config JSON", str(Path(config_path).expanduser()))
    ]

    checks.append(
        _preflight_model_path_check(
            "UQGrid RAW",
            config,
            "raw",
            config_path=config_path,
            uqgrid_root=_get_optional_attr(args, "uqgrid_root"),
        )
    )
    checks.append(
        _preflight_model_path_check(
            "UQGrid DYR",
            config,
            "dyr",
            config_path=config_path,
            uqgrid_root=_get_optional_attr(args, "uqgrid_root"),
        )
    )
    checks.append(
        _preflight_path_check(
            "generate_scenarios.py",
            Path(__file__).resolve().with_name("generate_scenarios.py"),
            fix="Keep generate_scenarios.py next to generate_scenarios_acopf_init.py.",
        )
    )

    checks.extend(
        [
            _preflight_import_check(
                "Python numpy",
                "numpy",
                import_func=import_func,
                fix="Install the UQGrid Python environment dependencies.",
            ),
            _preflight_import_check(
                "Python joblib",
                "joblib",
                import_func=import_func,
                fix="Install the UQGrid Python environment dependencies.",
            ),
            _preflight_import_check(
                "Python uqgrid",
                "uqgrid",
                import_func=import_func,
                import_module=False,
                fix="Install UQGrid in the active Python environment.",
            ),
        ]
    )

    integration_cfg = _integration_config_from_config(config)
    if not dynamic_replay:
        checks.append(_preflight_skip("PETSc", "skipped because this mode does not run dynamic replay"))
    elif not integration_cfg["petsc"]:
        checks.append(_preflight_skip("PETSc", "skipped because integration.petsc=false"))
    else:
        checks.append(
            _preflight_import_check(
                "PETSc petsc4py",
                "petsc4py",
                import_func=import_func,
                fix="Install UQGrid with the petsc extra, install petsc4py, or set integration.petsc=false.",
            )
        )

    if not require_acopf_paths:
        checks.append(
            _preflight_skip(
                "ExaJuGO",
                "skipped because ACOPF initialization is disabled for this run",
            )
        )
        return checks

    checks.append(
        _preflight_executable_check(
            "Julia executable",
            acopf_config.julia,
            which_func=which_func,
            fix="Provide --julia, acopf_initialization.julia, JULIA, or put julia on PATH.",
        )
    )
    checks.append(
        _preflight_path_check(
            "ExaJuGO root",
            acopf_config.exajugo_root,
            kind="dir",
            fix="Provide --exajugo-root, acopf_initialization.exajugo_root, or EXAJUGO_ROOT.",
        )
    )
    exajugo_root = acopf_config.exajugo_root
    checks.append(
        _preflight_path_check(
            "ACOPF sampling driver",
            Path(__file__).with_name("sample_acopf.jl"),
            fix="Keep sample_acopf.jl next to generate_scenarios_acopf_init.py.",
        )
    )
    checks.append(
        _preflight_path_check(
            "ExaJuGO SCACOPFSubproblems.jl",
            None if exajugo_root is None else exajugo_root / "modules" / "SCACOPFSubproblems.jl",
            fix="Point ExaJuGO root at a checkout containing modules/SCACOPFSubproblems.jl.",
        )
    )
    checks.append(
        _preflight_path_check(
            "ExaJuGO Project.toml",
            None if exajugo_root is None else exajugo_root / "Project.toml",
            fix="Point ExaJuGO root at a valid Julia project checkout.",
        )
    )
    checks.append(
        _preflight_path_check(
            "ExaJuGO base RAW",
            acopf_config.base_raw,
            fix="Provide --exajugo-base-raw, acopf_initialization.base_raw, or EXAJUGO_BASE_RAW.",
        )
    )
    checks.append(
        _preflight_path_check(
            "ExaJuGO base ROP",
            acopf_config.base_rop,
            fix="Provide --exajugo-base-rop, acopf_initialization.base_rop, or EXAJUGO_BASE_ROP.",
        )
    )
    return checks


def _preflight_failures(checks: Sequence[PreflightCheck]) -> list[PreflightCheck]:
    return [check for check in checks if check.status == "fail"]


def _emit_preflight_report(
    checks: Sequence[PreflightCheck],
    *,
    stream: Any | None = None,
) -> None:
    stream = sys.stderr if stream is None else stream
    print("Startup preflight:", file=stream)
    for check in checks:
        prefix = {"ok": "\u2713", "skip": "-", "fail": "\u2717"}.get(check.status, "?")
        print(f"{prefix} {check.label}: {check.message}", file=stream)
    failures = _preflight_failures(checks)
    if failures:
        print("Preflight failed. Fix the failed checks above and rerun.", file=stream)
        for failure in failures:
            if failure.fix:
                print(f"- {failure.label}: {failure.fix}", file=stream)


def _load_generate_scenarios_module() -> Any:
    module_name = "_uqgrid_generate_scenarios_for_acopf_init"
    if module_name in sys.modules:
        return sys.modules[module_name]

    script_path = Path(__file__).resolve().with_name("generate_scenarios.py")
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load generate_scenarios.py from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_powerflow_functions() -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    from uqgrid.io.parse import add_dyr, load_psse
    from uqgrid.simulation.pflow import runpf

    return load_psse, add_dyr, runpf


def _load_dynamic_functions() -> tuple[
    Callable[..., Any],
    Callable[..., Any],
    Callable[..., Any],
    Callable[..., Any],
]:
    from uqgrid.io.parse import add_dyr, load_psse
    from uqgrid.simulation.config import IntegrationConfig
    from uqgrid.simulation.dynamics import integrate_system

    return load_psse, add_dyr, IntegrationConfig, integrate_system


def parse_int_list(value: Any, *, default: Sequence[int] | None = None) -> list[int]:
    if value is None:
        if default is None:
            return []
        return [int(item) for item in default]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        return [int(part.strip()) for part in stripped.split(",") if part.strip()]
    return [int(item) for item in value]


def parse_float_list(value: Any, *, default: Sequence[float] | None = None) -> list[float]:
    if value is None:
        if default is None:
            return []
        return [float(item) for item in default]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        return [float(part.strip()) for part in stripped.split(",") if part.strip()]
    return [float(item) for item in value]


def _integration_config_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    integration_cfg = config.get("integration", {}) or {}
    if integration_cfg.get("arkimex"):
        raise ValueError("ARKIMEX has been removed. Choose a supported integration method.")
    validation_cfg = integration_cfg.get("power_flow_validation", {}) or {}
    return {
        "tend": integration_cfg.get("tend", 10.0),
        "dt": integration_cfg.get("dt", 1 / 120.0),
        "steps": integration_cfg.get("steps", -1),
        "method": integration_cfg.get("method", "cn"),
        "power_injection": integration_cfg.get("power_injection", False),
        "ton": integration_cfg.get("ton", 0.25),
        "toff": integration_cfg.get("toff", 0.4),
        "verbose": integration_cfg.get("verbose", False),
        "petsc": integration_cfg.get("petsc", False),
        "enforce_q_limits": integration_cfg.get("enforce_q_limits", True),
        "q_limit_tolerance": integration_cfg.get("q_limit_tolerance", 1e-8),
        "max_q_limit_iterations": integration_cfg.get("max_q_limit_iterations"),
        "power_flow_validation": dict(validation_cfg),
        "enforce_dynamic_limits": integration_cfg.get(
            "enforce_dynamic_limits", True
        ),
        "dynamic_limit_tolerance": integration_cfg.get(
            "dynamic_limit_tolerance", 1e-8
        ),
        "dynamic_limit_release_tolerance": integration_cfg.get(
            "dynamic_limit_release_tolerance", 1e-10
        ),
        "max_dynamic_limit_iterations": integration_cfg.get(
            "max_dynamic_limit_iterations", 20
        ),
    }


def _integration_contract_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    values = _integration_config_from_config(config)
    return _normalize_integration_contract(
        {
            "time_grid_contract": _TIME_GRID_CONTRACT,
            "method": values["method"],
            "petsc": values["petsc"],
            "dt": values["dt"],
            "steps": values["steps"],
            "tend": values["tend"],
            "ton": values["ton"],
            "toff": values["toff"],
            "enforce_q_limits": values["enforce_q_limits"],
            "q_limit_tolerance": values["q_limit_tolerance"],
            "max_q_limit_iterations": values["max_q_limit_iterations"],
            "power_flow_validation": values["power_flow_validation"],
            "enforce_dynamic_limits": values["enforce_dynamic_limits"],
            "dynamic_limit_tolerance": values["dynamic_limit_tolerance"],
            "dynamic_limit_release_tolerance": values[
                "dynamic_limit_release_tolerance"
            ],
            "max_dynamic_limit_iterations": values[
                "max_dynamic_limit_iterations"
            ],
        }
    )


def _power_flow_validation_from_sim(sim: Any) -> Any:
    if not isinstance(sim, Mapping):
        return None
    diagnostics = sim.get("power_flow_diagnostics")
    if diagnostics is None:
        return None
    return _json_safe(diagnostics)


def _dynamic_limit_diagnostics_from_sim(sim: Any) -> Any:
    if not isinstance(sim, Mapping):
        return None
    diagnostics = sim.get("dynamic_limit_diagnostics")
    if diagnostics is None:
        return None
    return _json_safe(diagnostics)


def _fault_failure_details(exc: Exception) -> dict[str, Any]:
    details = {
        "success": False,
        "accepted": False,
        "reject_reason": "dynamic_fault_failed",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "simulation_diverged": True,
        "file": None,
    }
    is_validation_error = any(
        cls.__name__ == "PowerFlowValidationError" for cls in type(exc).__mro__
    )
    diagnostics = getattr(exc, "diagnostics", None)
    if is_validation_error and isinstance(diagnostics, Mapping):
        details.update(
            {
                "reject_reason": "power_flow_validation_failed",
                "reject_stage": "power_flow_validation",
                "power_flow_validation": _json_safe(diagnostics),
                "simulation_diverged": False,
            }
        )
    is_dynamic_limit_error = any(
        cls.__name__ == "DynamicLimitError" for cls in type(exc).__mro__
    )
    if is_dynamic_limit_error and isinstance(diagnostics, Mapping):
        is_runtime = diagnostics.get("phase") == "runtime"
        details.update(
            {
                "reject_reason": (
                    "dynamic_limit_runtime_failed"
                    if is_runtime
                    else "dynamic_limit_initialization_failed"
                ),
                "reject_stage": (
                    "dynamic_limit_runtime"
                    if is_runtime
                    else "dynamic_limit_initialization"
                ),
                "dynamic_limit_diagnostics": _json_safe(diagnostics),
                "simulation_diverged": bool(is_runtime),
            }
        )
    return details


def _fault_group_failure_summary(
    fault_results: Sequence[Mapping[str, Any]],
    *,
    expected_count: int,
) -> tuple[list[Mapping[str, Any]], dict[str, int], str]:
    failed = [result for result in fault_results if not result.get("accepted")]
    failure_counts: dict[str, int] = {}
    for result in failed:
        reason = str(result.get("reject_reason", "dynamic_fault_failed"))
        failure_counts[reason] = failure_counts.get(reason, 0) + 1

    missing_count = max(0, int(expected_count) - len(fault_results))
    unexpected_count = max(0, len(fault_results) - int(expected_count))
    if missing_count:
        failure_counts["dynamic_fault_missing_result"] = missing_count
    if unexpected_count:
        failure_counts["dynamic_fault_unexpected_result"] = unexpected_count

    reject_reason = "dynamic_fault_failed"
    if not missing_count and not unexpected_count and len(failure_counts) == 1:
        reject_reason = next(iter(failure_counts))
    return failed, failure_counts, reject_reason


def _default_probml_basename(config: Mapping[str, Any], *, smoke: bool = False) -> str:
    storage = config.get("storage", {}) or {}
    configured = storage.get("probml_basename")
    if configured:
        return str(configured)
    model_name = str((config.get("model", {}) or {}).get("name", "uqgrid"))
    suffix = "_stage3_smoke" if smoke else ""
    return f"tsi_probml_fullinputs_{model_name}{suffix}"


def resolve_fault_locations(value: Any, *, n_bus: int) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str) and value.strip().lower() == "all":
        return list(range(int(n_bus)))
    return parse_int_list(value)


def _effective_n_jobs(requested_n_jobs: int | None, task_count: int) -> int:
    if task_count <= 0:
        return 0
    if requested_n_jobs is None:
        requested = task_count
    else:
        requested = int(requested_n_jobs)
    if requested == 0:
        raise ValueError("n_jobs must be nonzero")
    if requested < 0:
        requested = task_count
    return max(1, min(requested, task_count))


def export_delta_state_metadata(
    *,
    raw_path: str | Path,
    dyr_path: str | Path,
    output_path: str | Path,
    load_psse_func: Callable[..., Any] | None = None,
    add_dyr_func: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Export UQGrid state metadata once and return selected delta indices."""
    psys = None
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if load_psse_func is None or add_dyr_func is None:
            load_psse_func, add_dyr_func, _ = _load_powerflow_functions()
        psys = load_psse_func(str(raw_path))
        add_dyr_func(psys, str(dyr_path))
        try:
            psys.export_state_metadata(filename=str(output_path))
        except TypeError:
            psys.export_state_metadata(str(output_path))
        metadata = json.loads(output_path.read_text(encoding="utf-8"))
        indices = select_generator_delta_indices(metadata)
        return {
            "state_metadata_path": str(output_path),
            "delta_state_indices": indices,
            "delta_state_count": len(indices),
        }
    finally:
        if psys is not None:
            del psys
        gc.collect()


def replay_acopf_fault_task(
    task: FaultReplayTask,
    context: Mapping[str, Any],
    *,
    load_psse_func: Callable[..., Any] | None = None,
    add_dyr_func: Callable[..., Any] | None = None,
    integration_config_cls: Callable[..., Any] | None = None,
    integrate_system_func: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run one ACOPF-initialized dynamic fault replay task."""
    psys = None
    sim = None
    history = None
    tvec = None
    record = {
        "record_type": "fault_scenario",
        "scenario_id": task.scenario_id,
        "sample_idx": int(task.sample_idx),
        "operating_point_id": task.operating_point_id,
        "accepted_operating_point_index": int(task.accepted_operating_point_index),
        "initialization_source": str(context.get("initialization_source", "acopf")),
        "acopf_feasible": bool(context.get("acopf_feasible", True)),
        "fault_location": int(task.fault_location),
        "fault_impedance": float(task.fault_impedance),
        "fault_location_index": int(task.fault_location_index),
        "fault_impedance_index": int(task.fault_impedance_index),
        "accepted": False,
        "reject_reason": "dynamic_fault_failed",
    }
    try:
        if (
            load_psse_func is None
            or add_dyr_func is None
            or integration_config_cls is None
            or integrate_system_func is None
        ):
            (
                load_psse_func,
                add_dyr_func,
                integration_config_cls,
                integrate_system_func,
            ) = _load_dynamic_functions()

        parsed = parse_exajugo_basecase(
            context["basecase_path"],
            raw_path=context["case_raw_path"],
        )
        psys = load_psse_func(str(context["raw_path"]))
        add_dyr_func(psys, str(context["dyr_path"]))
        apply_summary = apply_exajugo_solution_to_psys(psys, parsed)
        psys.add_busfault(int(task.fault_location), float(task.fault_impedance))
        psys.createYbusComplex()
        cfg = integration_config_cls(**dict(context["integration_config"]))
        sim = integrate_system_func(psys, cfg)
        validation = _power_flow_validation_from_sim(sim)
        if validation is not None:
            record["power_flow_validation"] = validation
        dynamic_limits = _dynamic_limit_diagnostics_from_sim(sim)
        if dynamic_limits is not None:
            record["dynamic_limit_diagnostics"] = dynamic_limits
        history = sim.get("history") if isinstance(sim, Mapping) else None
        tvec = sim.get("tvec") if isinstance(sim, Mapping) else None
        if history is None:
            raise RuntimeError("UQGrid returned no history")

        tsi_final, tsi_min, tsi_t = compute_tsi_final_min_from_history(
            history,
            context["delta_state_indices"],
        )
        history_file = None
        if context.get("keep_fault_histories", False):
            history_dir = Path(context["history_dir"])
            history_dir.mkdir(parents=True, exist_ok=True)
            history_file = (
                history_dir
                / f"{task.scenario_id}_history.npz"
            )
            np.savez_compressed(
                history_file,
                history=history,
                tvec=np.asarray([]) if tvec is None else tvec,
                tsi=tsi_t,
            )

        final_time = None
        if tvec is not None:
            tvec_arr = np.asarray(tvec).reshape(-1)
            if tvec_arr.size:
                final_time = float(tvec_arr[-1])

        record.update(
            {
                "accepted": True,
                "reject_reason": None,
                "success": True,
                "simulation_diverged": False,
                "file": None,
                "history_file": None if history_file is None else str(history_file),
                "tsi_final": float(tsi_final),
                "tsi_min": float(tsi_min),
                "final_simulation_time_s": final_time,
                "base_mva": float(apply_summary["base_mva"]),
                "adjusted_shunts": int(apply_summary["adjusted_shunts"]),
                "num_loads": int(apply_summary["num_loads"]),
                "num_generators": int(apply_summary["num_generators"]),
            }
        )
        return record
    except Exception as exc:
        if context.get("debug_tracebacks", False):
            traceback.print_exc()
        record.update(_fault_failure_details(exc))
        return record
    finally:
        tvec = None
        history = None
        sim = None
        if psys is not None:
            del psys
        gc.collect()


def replay_uqgrid_fault_task(
    task: FaultReplayTask,
    context: Mapping[str, Any],
    *,
    load_psse_func: Callable[..., Any] | None = None,
    add_dyr_func: Callable[..., Any] | None = None,
    integration_config_cls: Callable[..., Any] | None = None,
    integrate_system_func: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run one dynamic fault replay task from a PF-screened UQGrid operating point."""
    psys = None
    sim = None
    history = None
    tvec = None
    record = {
        "record_type": "fault_scenario",
        "scenario_id": task.scenario_id,
        "sample_idx": int(task.sample_idx),
        "operating_point_id": task.operating_point_id,
        "accepted_operating_point_index": int(task.accepted_operating_point_index),
        "initialization_source": "uqgrid_pf",
        "acopf_feasible": False,
        "fault_location": int(task.fault_location),
        "fault_impedance": float(task.fault_impedance),
        "fault_location_index": int(task.fault_location_index),
        "fault_impedance_index": int(task.fault_impedance_index),
        "accepted": False,
        "reject_reason": "dynamic_fault_failed",
    }
    try:
        if (
            load_psse_func is None
            or add_dyr_func is None
            or integration_config_cls is None
            or integrate_system_func is None
        ):
            (
                load_psse_func,
                add_dyr_func,
                integration_config_cls,
                integrate_system_func,
            ) = _load_dynamic_functions()

        operating_point = context["operating_point"]
        psys = load_psse_func(str(context["raw_path"]))
        add_dyr_func(psys, str(context["dyr_path"]))
        p_load = np.asarray(operating_point["p_load_scaled"], dtype=float).reshape(-1)
        q_load = np.asarray(operating_point["q_load_scaled"], dtype=float).reshape(-1)
        p_gen = np.asarray(operating_point["p_gen_scaled"], dtype=float).reshape(-1)
        q_gen = np.asarray(operating_point["q_gen_scaled"], dtype=float).reshape(-1)
        psys.set_load_pq(p_load, q_load)
        psys.set_gen_pq(p_gen, q_gen)

        v_magnitudes = operating_point.get("pf_v_magnitudes")
        v_angles = operating_point.get("pf_v_angles")
        if v_magnitudes is not None and v_angles is not None:
            for bus_idx, bus in enumerate(psys.buses):
                bus.set_vinit(float(v_magnitudes[bus_idx]), float(v_angles[bus_idx]))

        psys.add_busfault(int(task.fault_location), float(task.fault_impedance))
        psys.createYbusComplex()
        cfg = integration_config_cls(**dict(context["integration_config"]))
        sim = integrate_system_func(psys, cfg)
        validation = _power_flow_validation_from_sim(sim)
        if validation is not None:
            record["power_flow_validation"] = validation
        dynamic_limits = _dynamic_limit_diagnostics_from_sim(sim)
        if dynamic_limits is not None:
            record["dynamic_limit_diagnostics"] = dynamic_limits
        history = sim.get("history") if isinstance(sim, Mapping) else None
        tvec = sim.get("tvec") if isinstance(sim, Mapping) else None
        if history is None:
            raise RuntimeError("UQGrid returned no history")

        tsi_final, tsi_min, tsi_t = compute_tsi_final_min_from_history(
            history,
            context["delta_state_indices"],
        )
        history_file = None
        if context.get("keep_fault_histories", False):
            history_dir = Path(context["history_dir"])
            history_dir.mkdir(parents=True, exist_ok=True)
            history_file = history_dir / f"{task.scenario_id}_history.npz"
            np.savez_compressed(
                history_file,
                history=history,
                tvec=np.asarray([]) if tvec is None else tvec,
                tsi=tsi_t,
            )

        final_time = None
        if tvec is not None:
            tvec_arr = np.asarray(tvec).reshape(-1)
            if tvec_arr.size:
                final_time = float(tvec_arr[-1])

        record.update(
            {
                "accepted": True,
                "reject_reason": None,
                "success": True,
                "simulation_diverged": False,
                "file": None,
                "history_file": None if history_file is None else str(history_file),
                "tsi_final": float(tsi_final),
                "tsi_min": float(tsi_min),
                "final_simulation_time_s": final_time,
                "num_loads": int(p_load.size),
                "num_generators": int(p_gen.size),
            }
        )
        return record
    except Exception as exc:
        if context.get("debug_tracebacks", False):
            traceback.print_exc()
        record.update(_fault_failure_details(exc))
        return record
    finally:
        tvec = None
        history = None
        sim = None
        if psys is not None:
            del psys
        gc.collect()


def write_exajugo_smoke_case(
    output_dir: str | Path,
    *,
    sample_idx: int,
    acopf_config: AcopfInitializationConfig,
    operating_point: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    case_root: str = "acopf_smoke",
) -> dict[str, Any]:
    """Write a load-patched ExaJuGO case for one PF-screened UQGrid candidate."""
    case_dir = Path(output_dir).expanduser() / str(case_root) / f"op_{int(sample_idx)}"
    case_raw = case_dir / "case.raw"
    case_rop = case_dir / "case.rop"

    p_load = np.asarray(operating_point["p_load_scaled"], dtype=np.float64).reshape(-1)
    q_load = np.asarray(operating_point["q_load_scaled"], dtype=np.float64).reshape(-1)
    raw_section = patch_raw_loads(acopf_config.base_raw, case_raw, p_load, q_load)
    case_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(acopf_config.base_rop, case_rop)

    case_metadata = {
        "sample_idx": int(sample_idx),
        "case_dir": str(case_dir),
        "case_raw": str(case_raw),
        "case_rop": str(case_rop),
        "base_raw": str(acopf_config.base_raw),
        "base_rop": str(acopf_config.base_rop),
        "base_mva": float(raw_section.base_mva),
        "n_load_rows": len(raw_section.load_rows),
        "total_p_load_pu": float(np.sum(p_load)),
        "total_q_load_uqgrid_pu": float(np.sum(q_load)),
        "total_q_load_raw_pu": float(-np.sum(q_load)),
        "operating_point_id": operating_point.get("operating_point_id"),
        "accepted_operating_point_index": operating_point.get(
            "accepted_operating_point_index"
        ),
        "diagnostics": operating_point.get("diagnostics", {}),
    }
    if metadata:
        case_metadata.update(metadata)
    _write_json(case_dir / "metadata.json", case_metadata)

    return {
        "case_dir": str(case_dir),
        "case_raw": str(case_raw),
        "case_rop": str(case_rop),
        "metadata": case_metadata,
    }


def run_exajugo_acopf(
    case_dir: str | Path,
    acopf_config: AcopfInitializationConfig,
    *,
    iteration_mode: str,
    iteration_seed: int,
    subprocess_run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Run ExaJuGO ACOPF and return a compact success/failure diagnostic."""
    case_dir = Path(case_dir).expanduser()
    solution_dir = case_dir / "acopf_solution"
    system_dir = case_dir / "acopf_system"
    stdout_path = case_dir / "acopf_stdout.txt"
    stderr_path = case_dir / "acopf_stderr.txt"
    final_path = system_dir / "Basecase_solution.txt"
    selected_path = solution_dir / "selected.txt"
    marker = solution_dir / "iteration.txt"
    # A failed rerun must never authorize a previously exported solution.
    marker.unlink(missing_ok=True)
    basecase_path = final_path if iteration_mode == "final" else selected_path
    command = [
        acopf_config.julia,
        f"--project={acopf_config.exajugo_root}",
        str(Path(__file__).resolve().with_name("sample_acopf.jl")),
        str(iteration_seed),
        iteration_mode,
        str(case_dir / "case.raw"),
        str(case_dir / "case.rop"),
        str(solution_dir),
        str(system_dir),
    ]

    start = time.monotonic()
    result: dict[str, Any] = {
        "record_type": "acopf_run",
        "case_dir": str(case_dir),
        "iteration_mode": iteration_mode,
        "iteration_seed": iteration_seed,
        "final_basecase_path": str(final_path),
        "command": command,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "basecase_path": str(basecase_path),
        "success": False,
        "accepted": False,
    }
    try:
        completed = subprocess_run(
            command,
            timeout=float(acopf_config.acopf_timeout_s),
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired as exc:
        stdout_path.write_text(_text_payload(exc.stdout), encoding="utf-8")
        stderr_path.write_text(_text_payload(exc.stderr), encoding="utf-8")
        result.update(
            {
                "duration_s": float(time.monotonic() - start),
                "returncode": None,
                "timeout_s": float(acopf_config.acopf_timeout_s),
                "reject_stage": "acopf",
                "reject_reason": "acopf_timeout",
                "error": str(exc),
            }
        )
        return result

    stdout_path.write_text(_text_payload(completed.stdout), encoding="utf-8")
    stderr_path.write_text(_text_payload(completed.stderr), encoding="utf-8")
    result.update(
        {
            "duration_s": float(time.monotonic() - start),
            "returncode": int(completed.returncode),
        }
    )
    if completed.returncode != 0:
        result.update(
            {
                "reject_stage": "acopf",
                "reject_reason": (
                    "acopf_no_eligible_iteration" if completed.returncode == 3 else "acopf_nonzero_exit"
                ),
            }
        )
        return result
    if not final_path.is_file() or not basecase_path.is_file():
        result.update(
            {
                "reject_stage": "acopf",
                "reject_reason": "acopf_missing_basecase",
            }
        )
        return result

    try:
        k, n = map(int, marker.read_text(encoding="utf-8").split())
        if not (1 <= k <= n) or (k == n) != (iteration_mode == "final"):
            raise ValueError(f"Unexpected {iteration_mode} iteration {k} of {n}")
    except (OSError, ValueError) as exc:
        result.update(reject_stage="acopf", reject_reason="acopf_invalid_iteration", error=str(exc))
        return result
    result["acopf_iteration"] = {"selected": k, "final": n, "seed": iteration_seed}
    result.update({"success": True, "accepted": True, "reject_reason": None})
    return result


def _pf_solution_attrs(pf_solution: Any) -> dict[str, Any]:
    attrs = {}
    for name in (
        "converged",
        "iterations",
        "initial_residual_norm",
        "final_residual_norm",
        "residual_norm",
    ):
        if hasattr(pf_solution, name):
            attrs[name] = getattr(pf_solution, name)
    return attrs


def _residual_from_attrs(attrs: Mapping[str, Any]) -> float | None:
    for name in ("final_residual_norm", "residual_norm", "initial_residual_norm"):
        value = attrs.get(name)
        if value is not None and np.isfinite(value):
            return float(value)
    return None


def _handoff_safe(value: Any) -> Any:
    value = _json_safe(value)
    if isinstance(value, dict):
        return {key: _handoff_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_handoff_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _read_exajugo_artifact(path: Path, specs: Mapping[str, tuple]) -> dict[str, Any]:
    """Read optional sectioned diagnostics without mistaking missing data for zero."""
    result = {"path": str(path), "status": "unavailable", "sections": {}}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        result["reason"] = str(exc)
        return result
    rows = {name: [] for name in specs}
    errors = {}
    found = set()
    section = None
    header = False
    for line in lines:
        line = line.strip()
        if line.startswith("--"):
            section = line if line in specs else None
            if section in found:
                errors[section] = "Duplicate section"
            found.add(section)
            header = True
            continue
        if section is None or not line:
            continue
        identifiers, values = specs[section]
        try:
            fields = _csv_row(line)
            if len(fields) != len(identifiers) + len(values):
                raise ValueError("Unexpected column count")
            if header:
                if fields[0].lower() != (
                    "bus" if identifiers == ("bus_id",) else "from"
                ):
                    raise ValueError("Missing or malformed diagnostic header")
                continue
            row = {name: int(fields[i]) for i, name in enumerate(identifiers)}
            numbers = [float(item) for item in fields[len(identifiers) :]]
            if not np.all(np.isfinite(numbers)):
                raise ValueError("Nonfinite diagnostic value")
            row.update(zip(values, numbers))
            if identifiers == ("bus_id",) and any(
                r["bus_id"] == row["bus_id"] for r in rows[section]
            ):
                raise ValueError("Duplicate bus identity")
            rows[section].append(row)
        except (ValueError, csv.Error) as exc:
            errors[section] = str(exc)
        finally:
            header = False
    for name in specs:
        if specs[name][0] == ("bus_id",) and not rows[name]:
            errors[name] = "No node diagnostic rows"
        valid = name in found and name not in errors
        result["sections"][name] = {
            "status": "available" if valid else "unavailable",
            "rows": rows[name] if valid else [],
            "reason": errors.get(name, None if valid else "Missing section"),
        }
    count = sum(s["status"] == "available" for s in result["sections"].values())
    result["status"] = (
        "available" if count == len(specs) else "partial" if count else "unavailable"
    )
    return result


def _associate_exajugo_rows(
    section: dict[str, Any], raw: Any, kind: str
) -> dict[str, Any]:
    if section.get("status") != "available" or raw is None:
        return {"status": "unavailable", "reason": "Source section or RAW unavailable"}
    if kind == "transformer" and getattr(raw, "transthree", []):
        return {
            "status": "unavailable",
            "reason": "Unsupported three-winding source representation",
        }
    buses = {int(bus.busn): bus.type for bus in raw.buses}
    elements = raw.branches if kind == "line" else raw.transformers
    active = [
        e
        for e in elements
        if e.status != 0 and buses.get(e.fbus, 4) != 4 and buses.get(e.tbus, 4) != 4
    ]
    expected = [(int(e.fbus), int(e.tbus)) for e in active]
    actual = [(r["from_bus_id"], r["to_bus_id"]) for r in section["rows"]]
    if actual != expected:
        return {
            "status": "unavailable",
            "reason": "RAW active count or endpoint sequence mismatch",
        }
    identities = [
        (min(e.fbus, e.tbus), max(e.fbus, e.tbus), e.ckt.strip("' ")) for e in active
    ]
    if len(set(identities)) != len(identities):
        return {"status": "unavailable", "reason": "Duplicate RAW circuit identities"}
    for row, element in zip(section["rows"], active):
        row.update(
            element_type=kind,
            circuit_id=element.ckt.strip("' "),
            rateA_mva=float(element.rateA),
        )
    return {"status": "available", "method": "validated_active_raw_order"}


def _handoff_branch_key(row: Mapping[str, Any]) -> tuple | None:
    keys = [
        row.get(name)
        for name in ("element_type", "from_bus_id", "to_bus_id", "circuit_id")
    ]
    if any(value is None for value in keys) or keys[0] not in {"line", "transformer"}:
        return None
    return keys[0], min(keys[1:3]), max(keys[1:3]), keys[3]


def _exajugo_handoff_artifacts(
    basecase_path: Path, case_raw_path: Path
) -> tuple[dict, dict, dict]:
    node = (
        "--node slack section",
        (("bus_id",), ("p_minus", "p_plus", "q_minus", "q_plus")),
    )
    ends = ("from_bus_id", "to_bus_id")
    slack_specs = dict(
        [
            node,
            ("--line slack section", (ends, ("from", "to"))),
            ("--transformer slack section", (ends, ("from", "to"))),
        ]
    )
    slack = _read_exajugo_artifact(
        basecase_path.parent / "Basecase_slacks.txt", slack_specs
    )
    flow = _read_exajugo_artifact(
        basecase_path.parent / "Basecase_power_flow.txt",
        {
            "--line section": (ends, ("p_from_mw", "p_to_mw")),
            "--transformer section": (ends, ("p_from_mw", "p_to_mw")),
        },
    )
    raw = None
    if slack["status"] != "unavailable" or flow["status"] != "unavailable":
        try:
            from uqgrid.io.parse_psse import read_raw

            raw = read_raw(str(case_raw_path))
        except Exception as exc:
            slack["raw_association_error"] = flow["raw_association_error"] = str(exc)
    slack_map, flow_map = {}, {}
    families = {}
    for family, marker, columns, unit in (
        ("p_balance", node[0], ("p_minus", "p_plus"), "MW"),
        ("q_balance", node[0], ("q_minus", "q_plus"), "MVAr"),
        ("line_thermal", "--line slack section", ("from", "to"), "MVA-equivalent"),
        (
            "transformer_thermal",
            "--transformer slack section",
            ("from", "to"),
            "MVA-equivalent",
        ),
    ):
        section = slack.get("sections", {}).get(
            marker, {"status": "unavailable", "rows": [], "reason": slack.get("reason")}
        )
        association = None
        if "thermal" in family:
            association = _associate_exajugo_rows(section, raw, family.split("_")[0])
            if association["status"] == "available":
                slack_map.update({_handoff_branch_key(r): r for r in section["rows"]})
        values = [r[c] for r in section["rows"] for c in columns]
        empty_unknown = not values and (association or {}).get("status") != "available"
        valid = section["status"] == "available" and not empty_unknown
        families[family] = {
            "status": "available" if valid else "unavailable",
            "reason": section.get("reason")
            or (
                "Empty source section not established by RAW" if empty_unknown else None
            ),
            "unit": unit,
            "row_count": len(section["rows"]),
            "min_signed": min(values) if values else None,
            "max_signed": max(values) if values else None,
            "max_nonnegative": max([0.0, *values]) if valid else None,
            "sum_nonnegative": float(np.maximum(values, 0.0).sum()) if valid else None,
            "top": sorted(
                section["rows"],
                key=lambda r: max(abs(r[c]) for c in columns),
                reverse=True,
            )[:10],
        }
        if association is not None:
            families[family]["association"] = association
    flow_sections = {}
    for marker, section in flow.get("sections", {}).items():
        kind = "line" if marker == "--line section" else "transformer"
        association = _associate_exajugo_rows(section, raw, kind)
        flow_sections[kind] = {
            "status": section["status"],
            "association": association,
            "reason": section.get("reason"),
        }
        if association["status"] == "available":
            flow_map.update({_handoff_branch_key(r): r for r in section["rows"]})
    result = {
        "slacks": {
            "path": slack["path"],
            "status": (
                "available"
                if all(f["status"] == "available" for f in families.values())
                else (
                    "partial"
                    if any(f["status"] == "available" for f in families.values())
                    else "unavailable"
                )
            ),
            "reason": slack.get("reason"),
            "families": families,
        },
        "power_flow": {
            "path": flow["path"],
            "status": flow["status"],
            "reason": flow.get("reason"),
            "sections": flow_sections,
            "q_s_status": "unavailable: source file contains P only",
        },
        "raw_association_error": slack.get("raw_association_error"),
    }
    return result, slack_map, flow_map


def _capture_handoff_state(psys: Any, pf: Any = None) -> dict[str, Any]:
    from types import SimpleNamespace
    from uqgrid.simulation.pflow import (
        compute_branch_loading_diagnostics,
        _solved_power_injections,
    )

    reverse = {value: key for key, value in getattr(psys, "ext2int", {}).items()}
    bus_ids = [
        None if getattr(b, "dummy", False) else reverse.get(i, getattr(b, "id", i))
        for i, b in enumerate(psys.buses)
    ]
    vm = np.asarray(
        pf.v_magnitudes if pf is not None else [b.v0m for b in psys.buses], dtype=float
    )
    va = np.asarray(
        (
            getattr(pf, "v_angles", np.full(vm.size, np.nan))
            if pf is not None
            else [getattr(b, "v0a", np.nan) for b in psys.buses]
        ),
        dtype=float,
    )
    pg = np.asarray(
        (
            getattr(pf, "gen_psch", np.full(len(psys.gens), np.nan))
            if pf is not None
            else [getattr(g, "psch", np.nan) for g in psys.gens]
        ),
        dtype=float,
    )
    qg = np.asarray(
        (
            getattr(pf, "gen_qsch", np.full(len(psys.gens), np.nan))
            if pf is not None
            else [getattr(g, "qsch", np.nan) for g in psys.gens]
        ),
        dtype=float,
    )
    branches = compute_branch_loading_diagnostics(
        psys, SimpleNamespace(v_magnitudes=vm, v_angles=va), top_n=None
    )
    mismatch = {"status": "unavailable"}
    try:
        if not all(np.all(np.isfinite(x)) for x in (vm, va, pg, qg)):
            raise ValueError("Incomplete finite state")
        _, _, implied = _solved_power_injections(psys, vm, va)
        scheduled = np.zeros(2 * psys.nbuses)
        for i, gen in enumerate(psys.gens):
            scheduled[2 * gen.bus] += pg[i]
            scheduled[2 * gen.bus + 1] += qg[i]
        residual = (implied - scheduled).reshape(-1, 2) * psys.basemva
        rows = [
            {"bus_id": bus_ids[i], "p_mw": float(p), "q_mvar": float(q)}
            for i, (p, q) in enumerate(residual)
        ]
        mismatch = {
            "status": "available",
            "max_abs_p_mw": float(np.max(np.abs(residual[:, 0]))),
            "max_abs_q_mvar": float(np.max(np.abs(residual[:, 1]))),
            "top": sorted(
                rows, key=lambda r: max(abs(r["p_mw"]), abs(r["q_mvar"])), reverse=True
            )[:10],
        }
    except Exception as exc:
        mismatch["reason"] = str(exc)
    return {
        "vm": vm,
        "va": va,
        "pg": pg,
        "qg": qg,
        "bus_ids": bus_ids,
        "generator_bus_ids": [bus_ids[g.bus] for g in psys.gens],
        "generator_ids": [normalize_unit_id(getattr(g, "idx", "")) for g in psys.gens],
        "base_mva": float(psys.basemva),
        "branch": branches,
        "nodal_mismatch": mismatch,
    }


def _compact_handoff_state(state: Mapping[str, Any]) -> dict[str, Any]:
    finite = state["vm"][np.isfinite(state["vm"])]
    return {
        "voltage_min_pu": float(finite.min()) if finite.size else None,
        "voltage_max_pu": float(finite.max()) if finite.size else None,
        "generator_dispatch": {
            "status": (
                "available"
                if np.isfinite(state["pg"]).all() and np.isfinite(state["qg"]).all()
                else "unavailable"
            ),
            "bus_ids": state["generator_bus_ids"],
            "unit_ids": state["generator_ids"],
            "p_mw": state["pg"] * state["base_mva"],
            "q_mvar": state["qg"] * state["base_mva"],
        },
        "nodal_mismatch": state["nodal_mismatch"],
        "branch": {
            **state["branch"],
            "loading_top": state["branch"]["loading_top"][:10],
        },
    }


def _compare_handoff_states(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    slack_map: Mapping,
    flow_map: Mapping,
) -> dict[str, Any]:
    def maximum(values):
        return (
            float(np.max(np.abs(values)))
            if values.size and np.isfinite(values).all()
            else None
        )

    dv = after["vm"] - before["vm"]
    da = np.rad2deg(np.angle(np.exp(1j * (after["va"] - before["va"]))))
    dp = (after["pg"] - before["pg"]) * before["base_mva"]
    dq = (after["qg"] - before["qg"]) * before["base_mva"]
    buses = [
        {"bus_id": bus, "delta_v_pu": float(v), "delta_angle_deg": float(a)}
        for bus, v, a in zip(before["bus_ids"], dv, da)
    ]
    generators = [
        {
            "generator_index": i,
            "bus_id": bus,
            "unit_id": before["generator_ids"][i],
            "delta_p_mw": float(p),
            "delta_q_mvar": float(q),
        }
        for i, (bus, p, q) in enumerate(zip(before["generator_bus_ids"], dp, dq))
    ]
    previous = {r["branch_index"]: r for r in before["branch"]["loading_top"]}
    branches = []
    for end in after["branch"]["loading_top"]:
        start = previous.get(end["branch_index"])
        if start is None:
            continue
        row = {
            "before": start,
            "after": end,
            "delta_loading": end["loading"] - start["loading"],
        }
        row["terminal_change_mva"] = max(
            float(
                np.hypot(
                    end[f"p_{side}_mw"] - start[f"p_{side}_mw"],
                    end[f"q_{side}_mvar"] - start[f"q_{side}_mvar"],
                )
            )
            for side in ("from", "to")
        )
        key = _handoff_branch_key(start)
        source_slack, source_flow = slack_map.get(key), flow_map.get(key)
        row["exajugo_thermal_slack"] = None
        row["exajugo_terminal_p"] = None
        for source, kind in ((source_slack, "slack"), (source_flow, "flow")):
            if source is None:
                continue
            same = source["from_bus_id"] == start["from_bus_id"]
            sides = ("from", "to") if same else ("to", "from")
            if kind == "slack":
                row["exajugo_thermal_slack"] = {
                    f"{side}_mva_equivalent": source[source_side]
                    for side, source_side in zip(("from", "to"), sides)
                }
                row["exajugo_zero_slack_allowance_mva"] = {
                    side: source["rateA_mva"]
                    * (
                        start[f"v_{side}_pu"]
                        if start["element_type"] == "line"
                        else 1.0
                    )
                    for side in ("from", "to")
                }
            else:
                row["exajugo_terminal_p"] = {
                    f"{side}_mw": source[f"p_{source_side}_mw"]
                    for side, source_side in zip(("from", "to"), sides)
                }
                row["imported_minus_exajugo_p_mw"] = {
                    side: start[f"p_{side}_mw"]
                    - row["exajugo_terminal_p"][f"{side}_mw"]
                    for side in ("from", "to")
                }
                row["solved_minus_exajugo_p_mw"] = {
                    side: end[f"p_{side}_mw"] - row["exajugo_terminal_p"][f"{side}_mw"]
                    for side in ("from", "to")
                }
        branches.append(row)
    return {
        "max_abs_voltage_change_pu": maximum(dv),
        "max_abs_angle_change_deg": maximum(da),
        "max_abs_p_gen_change_mw": maximum(dp),
        "max_abs_q_gen_change_mvar": maximum(dq),
        "max_terminal_power_change_mva": max(
            (r["terminal_change_mva"] for r in branches), default=None
        ),
        "voltage_change_top": sorted(
            buses,
            key=lambda r: abs(r["delta_v_pu"]) if np.isfinite(r["delta_v_pu"]) else -1,
            reverse=True,
        )[:10],
        "angle_change_top": sorted(
            buses,
            key=lambda r: (
                abs(r["delta_angle_deg"]) if np.isfinite(r["delta_angle_deg"]) else -1
            ),
            reverse=True,
        )[:10],
        "generator_change_top": sorted(
            generators,
            key=lambda r: (
                max(abs(r["delta_p_mw"]), abs(r["delta_q_mvar"]))
                if np.isfinite(r["delta_p_mw"]) and np.isfinite(r["delta_q_mvar"])
                else -1
            ),
            reverse=True,
        )[:10],
        "branch_change_top": sorted(
            branches, key=lambda r: r["terminal_change_mva"], reverse=True
        )[:10],
        "branch_loading_before_top": sorted(
            branches, key=lambda r: r["before"]["loading"], reverse=True
        )[:10],
        "branch_loading_after_top": sorted(
            branches, key=lambda r: r["after"]["loading"], reverse=True
        )[:10],
        "compared_branch_count": len(branches),
    }


class _SlackRedistributionError(RuntimeError):
    def __init__(self, reason: str, diagnostics: Mapping[str, Any]):
        super().__init__(reason)
        self.reason = reason
        self.diagnostics = {**diagnostics, "reason": reason}


def _redistribute_slack_pg(
    psys: Any,
    pf_solution: Any,
    *,
    runpf_func: Callable[..., Any],
    pf_settings: Mapping[str, Any],
    cap_mw: float,
    generator_tolerance_pu: float,
    verbose: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Relieve upper slack Pg excess by sharing bounded MW increases over headroom."""
    from uqgrid.simulation.pflow import _island_slack_diagnostics

    gs = _load_generate_scenarios_module()
    slack = gs._slack_generator_mask(psys)
    lower, upper = psys.get_pgen_bounds()
    base = float(psys.basemva)
    pg = np.asarray(pf_solution.gen_psch, dtype=float)
    excess = float(np.max((pg - upper)[slack], initial=0.0))
    info = {
        "cap_mw": cap_mw, "applied": False, "passes": 0, "added_mw": 0.0,
        "initial_excess_mw": excess * base, "final_excess_mw": excess * base,
    }
    if excess <= generator_tolerance_pu:
        return pf_solution, info
    if slack.sum() != 1 or _island_slack_diagnostics(psys)["island_count"] != 1:
        raise _SlackRedistributionError("slack_redistribution_unsupported_topology", info)

    idx = int(np.flatnonzero(slack)[0])
    room = float(np.maximum(upper - pg, 0.0)[~slack].sum())
    limit = min(cap_mw / base, room)
    limit_reason = (
        "slack_redistribution_cap_exceeded" if cap_mw / base <= room
        else "slack_redistribution_insufficient_headroom"
    )
    # Every trial starts from the original schedule. The cap includes loss corrections.
    previous_move, previous_gap = 0.0, excess
    move = min(excess, limit)
    margin = max(generator_tolerance_pu, 1e-8)
    failure = "slack_redistribution_not_converged"
    try:
        for _ in range(8):
            if move <= 0 or not np.isfinite(move):
                raise _SlackRedistributionError(limit_reason if not limit else failure, info)
            allocation = gs._redistribute_active_power_mismatch(
                pg, lower, upper, move, participation_mask=~slack,
                policy="headroom", return_diagnostics=True,
            )
            if allocation["unresolved_mismatch"] > 1e-9:
                raise _SlackRedistributionError("slack_redistribution_insufficient_headroom", info)
            for i in np.flatnonzero(~slack):
                psys.gens[i].psch = allocation["p_gen"][i]
            info["added_mw"] = allocation["applied_mismatch"] * base
            info["passes"] += 1
            try:
                solved = runpf_func(psys, verbose=verbose, **pf_settings)
            except Exception as exc:
                raise _SlackRedistributionError(failure, {**info, "error": str(exc)}) from exc
            gap = float(solved.gen_psch[idx] - upper[idx])
            info["final_excess_mw"] = max(gap, 0.0) * base
            if not np.isfinite(gap) or not getattr(solved, "converged", True):
                raise _SlackRedistributionError(failure, info)
            if -margin <= gap <= 0 or (move == limit and gap <= generator_tolerance_pu):
                info["applied"] = True
                return solved, info
            if move == limit and gap > generator_tolerance_pu:
                raise _SlackRedistributionError(limit_reason, info)
            # Secant step for the total MW move, targeting just inside the Pg limit.
            if gap == previous_gap:
                break
            step = (gap + margin / 2) * (move - previous_move) / (gap - previous_gap)
            previous_move, previous_gap = move, gap
            move = min(move - step, limit)
        raise _SlackRedistributionError(failure, info)
    except _SlackRedistributionError:
        for i in np.flatnonzero(~slack):
            psys.gens[i].psch = pg[i]
        raise


def _write_redispatched_basecase(path: Path, parsed: ParsedExaJuGOBasecase, psys: Any) -> Path:
    """Preserve sampled controls and write the Pg schedule used for the validated PF."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = lines.index("--generator section") + 2
    rows = [i for i in range(start, len(lines)) if lines[i].strip()]
    for gen, j in zip(psys.gens, np.flatnonzero(parsed.nonzero_gen_mask)):
        i = rows[j]
        fields = lines[i].split(",")
        fields[2] = f" {gen.psch * psys.basemva:.17g}"
        lines[i] = ",".join(fields)
    replay = path.with_name("replay.txt")
    replay.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return replay


def _validate_replay_handoff(
    *,
    raw_path: str | Path,
    dyr_path: str | Path,
    source: str,
    pf_residual_tol: float,
    integration_config: Mapping[str, Any] | None = None,
    operating_point: Mapping[str, Any] | None = None,
    basecase_path: str | Path | None = None,
    case_raw_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    sample_idx: int = 0,
    operating_point_id: str | None = None,
    verbose: bool = False,
    load_psse_func: Callable[..., Any] | None = None,
    add_dyr_func: Callable[..., Any] | None = None,
    runpf_func: Callable[..., Any] | None = None,
    slack_redistribution_cap_mw: float | None = None,
    acopf_iteration: Mapping[str, int] | None = None,
    validate_pf_func: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Check the replay PF contract once, retaining imported/solved diagnostics."""
    cfg = _integration_config_from_config({"integration": integration_config or {}})
    policy = _normalize_power_flow_validation_contract(cfg["power_flow_validation"])
    pf_settings = {
        key: cfg[key]
        for key in ("enforce_q_limits", "q_limit_tolerance", "max_q_limit_iterations")
    }
    stage = "post_acopf_pf" if source == "acopf" else "post_uqgrid_pf"
    summary = {
        "record_type": f"{stage}_validation",
        "success": False,
        "accepted": False,
        "reject_stage": stage,
        "reject_reason": f"{stage}_error",
        "raw_path": str(raw_path),
        "dyr_path": str(dyr_path),
        "initialization_source": source,
    }
    artifacts, slack_map, flow_map = {}, {}, {}
    if source == "acopf":
        summary["acopf_iteration"] = acopf_iteration
        artifacts, slack_map, flow_map = _exajugo_handoff_artifacts(
            Path(basecase_path), Path(case_raw_path)
        )
        summary.update(
            basecase_path=str(basecase_path), case_raw_path=str(case_raw_path)
        )
        artifacts.update(
            {
                name: {
                    "path": str(path),
                    "status": "available" if Path(path).is_file() else "unavailable",
                }
                for name, path in (
                    ("basecase", basecase_path),
                    ("patched_raw", case_raw_path),
                )
            }
        )
    else:
        artifacts = {
            name: {"status": "not_applicable", "reason": "Direct UQGrid initialization"}
            for name in ("slacks", "power_flow", "basecase", "patched_raw")
        }
    report = {
        "report_version": 1,
        "handoff_correctness_version": _HANDOFF_CORRECTNESS_VERSION,
        "sample_idx": int(sample_idx),
        "operating_point_id": operating_point_id,
        "initialization_source": source,
        "effective_validation_settings": {
            **pf_settings,
            "baseline_residual_tolerance": float(pf_residual_tol),
            "power_flow_validation": policy,
            "full_limit_validation": "enabled" if policy["enabled"] else "disabled",
        },
        "flow_definitions": {
            "before": "UQGrid evaluated at imported voltages",
            "after": "UQGrid evaluated at PF-solved voltages",
            "loading": (
                "max(abs(S_from), abs(S_to)) / RATEA for lines and two-winding transformers; "
                "abs(S_physical_terminal) / RATEA for three-winding legs (fixed MVA)"
            ),
            "exajugo_line_allowance": "RATEA * terminal_voltage_pu + thermal_slack",
            "mismatch": "network injection plus load minus scheduled generation",
            "source_q_s": "unavailable; optional ExaJuGO flow file contains terminal P only",
        },
        "source_artifacts": artifacts,
        "before": None,
        "after": None,
        "comparisons": None,
    }
    psys = None
    before = after = None
    try:
        if load_psse_func is None or add_dyr_func is None or runpf_func is None:
            defaults = _load_powerflow_functions()
            load_psse_func = load_psse_func or defaults[0]
            add_dyr_func = add_dyr_func or defaults[1]
            runpf_func = runpf_func or defaults[2]
        psys = load_psse_func(str(raw_path))
        add_dyr_func(psys, str(dyr_path))
        if source == "acopf":
            parsed = parse_exajugo_basecase(basecase_path, raw_path=case_raw_path)
            summary.update(apply_exajugo_solution_to_psys(psys, parsed))
        else:
            psys.set_load_pq(
                np.asarray(operating_point["p_load_scaled"], dtype=float),
                np.asarray(operating_point["q_load_scaled"], dtype=float),
            )
            psys.set_gen_pq(
                np.asarray(operating_point["p_gen_scaled"], dtype=float),
                np.asarray(operating_point["q_gen_scaled"], dtype=float),
            )
            vm = operating_point.get("pf_v_magnitudes")
            va = operating_point.get("pf_v_angles")
            if vm is not None and va is not None:
                if len(vm) != psys.nbuses or len(va) != psys.nbuses:
                    raise ValueError(
                        "PF voltage initialization does not match UQGrid buses"
                    )
                for bus, magnitude, angle in zip(psys.buses, vm, va):
                    bus.set_vinit(float(magnitude), float(angle))
            summary.update(
                base_mva=float(psys.basemva),
                num_loads=len(psys.loads),
                num_generators=len(psys.gens),
                adjusted_shunts=0,
            )
        summary["num_buses"] = int(psys.nbuses)
        psys.createYbusComplex()
        before = _capture_handoff_state(psys)
        report["before"] = _compact_handoff_state(before)
        pf_solution = runpf_func(psys, verbose=verbose, **pf_settings)
        if source == "acopf" and slack_redistribution_cap_mw is not None:
            pf_solution, redistribution = _redistribute_slack_pg(
                psys, pf_solution, runpf_func=runpf_func, pf_settings=pf_settings,
                cap_mw=slack_redistribution_cap_mw,
                generator_tolerance_pu=policy["generator_limit_tolerance"],
                verbose=verbose,
            )
            summary["slack_redistribution"] = redistribution
            if redistribution["applied"]:
                report["replay_p_gen_mw"] = [g.psch * psys.basemva for g in psys.gens]
        after = _capture_handoff_state(psys, pf_solution)
        report["after"] = _compact_handoff_state(after)
        report["comparisons"] = _compare_handoff_states(
            before, after, slack_map, flow_map
        )
        attrs = _pf_solution_attrs(pf_solution)
        residual = next(
            (
                float(attrs[key])
                for key in (
                    "final_residual_norm",
                    "residual_norm",
                    "initial_residual_norm",
                )
                if attrs.get(key) is not None
            ),
            None,
        )
        summary.update(
            voltage_min_pu=report["after"]["voltage_min_pu"],
            voltage_max_pu=report["after"]["voltage_max_pu"],
            pf_solution_attrs=attrs,
            pf_residual=residual,
            pf_residual_tol=float(pf_residual_tol),
        )
        if attrs.get("converged") is not None and not bool(attrs["converged"]):
            summary["reject_reason"] = f"{stage}_not_converged"
        elif residual is not None and (
            not np.isfinite(residual) or residual > pf_residual_tol
        ):
            summary["reject_reason"] = f"{stage}_residual_too_large"
        elif not np.isfinite(after["vm"]).all() or not np.isfinite(after["va"]).all():
            summary["reject_reason"] = f"{stage}_nonfinite_voltages"
        else:
            summary.update(
                success=True, accepted=True, reject_reason=None, reject_stage=None
            )
        if policy["enabled"]:
            if validate_pf_func is None:
                from uqgrid.simulation.pflow import validate_power_flow_solution

                validate_pf_func = validate_power_flow_solution
            validation = validate_pf_func(
                psys, pf_solution, **{k: v for k, v in policy.items() if k != "enabled"}
            )
            report["power_flow_validation"] = validation
            summary["power_flow_validation"] = {
                k: validation.get(k) for k in ("valid", "failure_reasons")
            }
            if not validation["valid"]:
                summary.update(
                    success=False,
                    accepted=False,
                    reject_stage=stage,
                    reject_reason=f"{stage}_validation_failed",
                )
        if summary["accepted"] and summary.get("slack_redistribution", {}).get("applied"):
            summary["replay_basecase_path"] = str(
                _write_redispatched_basecase(Path(basecase_path), parsed, psys)
            )
    except _SlackRedistributionError as exc:
        summary.update(reject_reason=exc.reason, slack_redistribution=exc.diagnostics)
    except Exception as exc:
        summary.update(
            success=False,
            accepted=False,
            error_type=type(exc).__name__,
            error=str(exc),
            reject_stage=stage,
            reject_reason=f"{stage}_error",
        )
    finally:
        if psys is not None:
            del psys
        gc.collect()

    report["validation_outcome"] = dict(summary)
    comparison = report["comparisons"] or {}
    compact = {
        "full_limit_validation": report["effective_validation_settings"][
            "full_limit_validation"
        ],
        "accepted": summary["accepted"],
        "max_abs_voltage_change_pu": comparison.get("max_abs_voltage_change_pu"),
        "max_abs_angle_change_deg": comparison.get("max_abs_angle_change_deg"),
        "max_abs_p_gen_change_mw": comparison.get("max_abs_p_gen_change_mw"),
        "max_abs_q_gen_change_mvar": comparison.get("max_abs_q_gen_change_mvar"),
        "slacks_status": artifacts["slacks"]["status"],
        "source_flow_status": artifacts["power_flow"]["status"],
        "loading_before_max": (report["before"] or {})
        .get("branch", {})
        .get("loading_max"),
        "loading_after_max": (report["after"] or {})
        .get("branch", {})
        .get("loading_max"),
        "slack_max_nonnegative": {
            family: {"value": values["max_nonnegative"], "unit": values["unit"]}
            for family, values in artifacts["slacks"].get("families", {}).items()
        },
    }
    if source == "acopf":
        compact["acopf_iteration"] = acopf_iteration
        compact["slack_redistribution"] = summary.get("slack_redistribution")
    summary["handoff_summary"] = compact
    if output_dir is not None:
        path = Path(output_dir) / "handoff_diagnostics" / f"op_{int(sample_idx)}.json"
        # Do not turn report-write failures into ordinary candidate rejections.
        _write_json(path, _handoff_safe(report))
        summary["handoff_report_path"] = str(path)
    return _handoff_safe(summary)


def validate_acopf_power_flow(
    *,
    raw_path: str | Path,
    dyr_path: str | Path,
    basecase_path: str | Path,
    case_raw_path: str | Path,
    pf_residual_tol: float,
    **kwargs: Any,
) -> dict[str, Any]:
    """Import an ExaJuGO basecase and check the shared replay PF contract."""
    return _validate_replay_handoff(
        raw_path=raw_path,
        dyr_path=dyr_path,
        source="acopf",
        basecase_path=basecase_path,
        case_raw_path=case_raw_path,
        pf_residual_tol=pf_residual_tol,
        **kwargs,
    )


def _summarize_smoke_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    reject_counts: dict[str, int] = {}
    for record in records:
        reason = record.get("reject_reason")
        if reason:
            reject_counts[str(reason)] = reject_counts.get(str(reason), 0) + 1
    return {
        "total_records": len(records),
        "accepted_records": sum(1 for record in records if record.get("accepted")),
        "rejected_records": sum(1 for record in records if record.get("accepted") is False),
        "reject_reason_counts": reject_counts,
    }


def _write_smoke_diagnostics(
    output_dir: str | Path,
    *,
    progress: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
) -> None:
    output_dir = Path(output_dir).expanduser()
    _write_json(output_dir / "acopf_init_progress.json", progress)
    _write_jsonl(output_dir / "acopf_init_diagnostics.jsonl", records)
    _write_json(
        output_dir / "acopf_init_diagnostics_summary.json",
        _summarize_smoke_records(records),
    )


def _smoke_progress(
    *,
    accepted: bool,
    sample_idx: int,
    reject_reason: str | None = None,
    records_written: int = 0,
) -> dict[str, Any]:
    return {
        "stage": "stage_2_acopf_smoke",
        "target_accepted_scenarios": 1,
        "accepted_count": 1 if accepted else 0,
        "next_sample_idx": int(sample_idx) + (1 if accepted else 0),
        "last_sample_idx": int(sample_idx),
        "accepted": bool(accepted),
        "reject_reason": reject_reason,
        "diagnostic_records": int(records_written),
    }


def run_acopf_smoke(
    *,
    config_path: str | Path,
    output_dir: str | Path,
    acopf_config: AcopfInitializationConfig,
    target_accepted_scenarios: int = 1,
    sample_idx_start: int = 0,
    uqgrid_root: str | Path | None = None,
    pf_verbose: bool = False,
    use_source_seed_for_samples: bool = False,
    candidate_func: Callable[..., Mapping[str, Any]] | None = None,
    op_config_resolver: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    acopf_runner_func: Callable[..., Mapping[str, Any]] = run_exajugo_acopf,
    pf_validator_func: Callable[..., Mapping[str, Any]] = validate_acopf_power_flow,
) -> dict[str, Any]:
    """Run the ACOPF handoff smoke path for one PF-screened operating point."""
    if int(target_accepted_scenarios) != 1:
        raise ValueError("ACOPF smoke mode supports exactly one accepted scenario")

    config_path = Path(config_path).expanduser()
    config = _load_json_config(config_path)
    if candidate_func is None or op_config_resolver is None:
        gs = _load_generate_scenarios_module()
        candidate_func = candidate_func or gs._prepare_operating_point_candidate
        op_config_resolver = op_config_resolver or gs._resolve_operating_point_config

    model_cfg = config["model"]
    raw_path = _resolve_model_path(
        model_cfg["raw"],
        config_path=config_path,
        uqgrid_root=uqgrid_root,
    )
    dyr_path = _resolve_model_path(
        model_cfg["dyr"],
        config_path=config_path,
        uqgrid_root=uqgrid_root,
    )
    pert_cfg = config.get("perturbation", {})
    op_cfg = dict(op_config_resolver(config.get("operating_point", {})))
    scenario = {
        "sample_idx": int(sample_idx_start),
        "operating_point_id": f"acopf-smoke-op-{int(sample_idx_start)}",
        "accepted_operating_point_index": 0,
    }

    records: list[Mapping[str, Any]] = []
    # Use source_seed for sample generation if requested, otherwise use default 1234
    effective_global_seed = acopf_config.source_seed if use_source_seed_for_samples else 1234
    prep = candidate_func(
        str(raw_path),
        str(dyr_path),
        scenario,
        scenario["operating_point_id"],
        noise_type=pert_cfg.get("load_noise_type", config.get("noise_type", "normal")),
        noise_var=pert_cfg.get("load_noise_var", config.get("noise_var", 0.1)),
        global_seed=effective_global_seed,
        balance_generation=pert_cfg.get("balance_generation", True),
        perturb_loads=pert_cfg.get("perturb_loads", True),
        perturb_gens=pert_cfg.get("perturb_gens", True),
        load_noise_type=pert_cfg.get("load_noise_type"),
        gen_noise_type=pert_cfg.get("gen_noise_type"),
        load_noise_var=pert_cfg.get("load_noise_var"),
        gen_noise_var=pert_cfg.get("gen_noise_var"),
        keep_power_factor=pert_cfg.get("keep_power_factor", True),
        clamp_gens=pert_cfg.get("clamp_gens", True),
        load_scale=pert_cfg.get("load_scale", 1.0),
        load_mean_shift=pert_cfg.get("load_mean_shift", 0.0),
        generation_dispatch_init=pert_cfg.get("generation_dispatch_init", "perturbed"),
        operating_point_config=op_cfg,
    )
    records.extend(prep.get("diagnostics_attempts") or [])
    prep_diag = prep.get("diagnostics") or {}
    if prep.get("rejected") or not prep.get("operating_point"):
        record = {
            **prep_diag,
            "record_type": "acopf_smoke",
            "accepted": False,
            "reject_stage": "pre_pf",
            "reject_reason": prep_diag.get("reject_reason", "operating_point_rejected"),
        }
        records.append(record)
        progress = _smoke_progress(
            accepted=False,
            sample_idx=int(sample_idx_start),
            reject_reason=str(record["reject_reason"]),
            records_written=len(records),
        )
        _write_smoke_diagnostics(output_dir, progress=progress, records=records)
        return progress

    case_info = write_exajugo_smoke_case(
        output_dir,
        sample_idx=int(sample_idx_start),
        acopf_config=acopf_config,
        operating_point=prep["operating_point"],
        metadata={"raw_path": str(raw_path), "dyr_path": str(dyr_path)},
    )
    acopf_result = dict(acopf_runner_func(
        case_info["case_dir"], acopf_config, **_acopf_draw(acopf_config.source_seed, sample_idx_start, sample_idx_start)
    ))
    records.append(acopf_result)
    if not acopf_result.get("success"):
        progress = _smoke_progress(
            accepted=False,
            sample_idx=int(sample_idx_start),
            reject_reason=str(acopf_result.get("reject_reason", "acopf_failed")),
            records_written=len(records),
        )
        _write_smoke_diagnostics(output_dir, progress=progress, records=records)
        return progress

    pf_summary = dict(
        pf_validator_func(
            raw_path=raw_path,
            dyr_path=dyr_path,
            basecase_path=acopf_result["basecase_path"],
            acopf_iteration=acopf_result.get("acopf_iteration"),
            slack_redistribution_cap_mw=acopf_config.slack_redistribution_cap_mw,
            case_raw_path=case_info["case_raw"],
            pf_residual_tol=float(op_cfg.get("pf_residual_tol", 1e-8)),
            integration_config=_integration_config_from_config(config),
            output_dir=output_dir,
            sample_idx=int(sample_idx_start),
            operating_point_id=scenario["operating_point_id"],
            verbose=pf_verbose,
        )
    )
    records.append(pf_summary)
    if not pf_summary.get("success"):
        progress = _smoke_progress(
            accepted=False,
            sample_idx=int(sample_idx_start),
            reject_reason=str(pf_summary.get("reject_reason", "post_acopf_pf_failed")),
            records_written=len(records),
        )
        _write_smoke_diagnostics(output_dir, progress=progress, records=records)
        return progress

    smoke_record = {
        "record_type": "acopf_smoke",
        "sample_idx": int(sample_idx_start),
        "operating_point_id": scenario["operating_point_id"],
        "accepted_operating_point_index": 0,
        "accepted": True,
        "reject_reason": None,
        "case_dir": case_info["case_dir"],
        "basecase_path": pf_summary.get("replay_basecase_path", acopf_result["basecase_path"]),
        "pre_acopf_attempts": prep_diag.get("attempts"),
        "pre_acopf_pf_residual": prep_diag.get("pf_residual"),
        "post_acopf_pf_validation": pf_summary,
        "handoff_report_path": pf_summary.get("handoff_report_path"),
        "handoff_summary": pf_summary.get("handoff_summary"),
    }
    records.append(smoke_record)
    progress = _smoke_progress(
        accepted=True,
        sample_idx=int(sample_idx_start),
        records_written=len(records),
    )
    _write_smoke_diagnostics(output_dir, progress=progress, records=records)
    return progress


def prepare_acopf_replay_context(
    *,
    config_path: str | Path,
    output_dir: str | Path,
    acopf_config: AcopfInitializationConfig,
    target_accepted_scenarios: int = 1,
    sample_idx_start: int = 0,
    uqgrid_root: str | Path | None = None,
    pf_verbose: bool = False,
    use_source_seed_for_samples: bool = False,
    smoke_func: Callable[..., Mapping[str, Any]] = run_acopf_smoke,
) -> dict[str, Any]:
    """Run ACOPF smoke and reconstruct the accepted context for replay."""
    output_dir = Path(output_dir).expanduser()
    progress = dict(
        smoke_func(
            config_path=config_path,
            output_dir=output_dir,
            acopf_config=acopf_config,
            target_accepted_scenarios=target_accepted_scenarios,
            sample_idx_start=sample_idx_start,
            uqgrid_root=uqgrid_root,
            pf_verbose=pf_verbose,
            use_source_seed_for_samples=use_source_seed_for_samples,
        )
    )
    records = _read_jsonl(output_dir / "acopf_init_diagnostics.jsonl")
    if not progress.get("accepted"):
        return {
            "success": False,
            "accepted": False,
            "progress": progress,
            "records": records,
            "reject_reason": progress.get("reject_reason", "acopf_smoke_failed"),
        }

    config = _load_json_config(config_path)
    model_cfg = config["model"]
    raw_path = _resolve_model_path(
        model_cfg["raw"],
        config_path=config_path,
        uqgrid_root=uqgrid_root,
    )
    dyr_path = _resolve_model_path(
        model_cfg["dyr"],
        config_path=config_path,
        uqgrid_root=uqgrid_root,
    )
    sample_idx = int(sample_idx_start)
    case_dir = output_dir / "acopf_smoke" / f"op_{sample_idx}"
    case_raw = case_dir / "case.raw"
    pf_summary = next(
        (
            record
            for record in records
            if record.get("record_type") == "post_acopf_pf_validation"
        ),
        {},
    )
    smoke_record = next(
        (
            record
            for record in records
            if record.get("record_type") == "acopf_smoke" and record.get("accepted")
        ),
        {},
    )
    basecase_path = Path(smoke_record["basecase_path"])
    parsed = parse_exajugo_basecase(basecase_path, raw_path=case_raw)
    return {
        "success": True,
        "accepted": True,
        "progress": progress,
        "records": records,
        "config": config,
        "raw_path": raw_path,
        "dyr_path": dyr_path,
        "case_dir": case_dir,
        "case_raw_path": case_raw,
        "basecase_path": basecase_path,
        "parsed_basecase": parsed,
        "post_acopf_pf_validation": pf_summary,
        "handoff_report_path": pf_summary.get("handoff_report_path"),
        "handoff_summary": pf_summary.get("handoff_summary"),
        "sample_idx": sample_idx,
        "operating_point_id": smoke_record.get(
            "operating_point_id",
            f"acopf-smoke-op-{sample_idx}",
        ),
        "accepted_operating_point_index": int(
            smoke_record.get("accepted_operating_point_index", 0)
        ),
        "pre_acopf_attempts": smoke_record.get("pre_acopf_attempts"),
        "pre_acopf_pf_residual": smoke_record.get("pre_acopf_pf_residual"),
        "base_mva": float(pf_summary.get("base_mva", 100.0)),
    }


def prepare_uqgrid_candidate_context(
    *,
    config_path: str | Path,
    output_dir: str | Path,
    sample_idx: int,
    accepted_operating_point_index: int,
    target_accepted_scenarios: int,
    max_total_attempts: int,
    remaining_attempts: int,
    source_seed: int = 1234,
    use_source_seed_for_samples: bool = False,
    uqgrid_root: str | Path | None = None,
    pf_verbose: bool = False,
    candidate_func: Callable[..., Mapping[str, Any]] | None = None,
    op_config_resolver: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    pf_validator_func: Callable[..., Mapping[str, Any]] = _validate_replay_handoff,
) -> dict[str, Any]:
    """Prepare one PF-screened candidate for direct UQGrid dynamic replay."""
    config_path = Path(config_path).expanduser()
    config = _load_json_config(config_path)
    if candidate_func is None or op_config_resolver is None:
        gs = _load_generate_scenarios_module()
        candidate_func = candidate_func or gs._prepare_operating_point_candidate
        op_config_resolver = op_config_resolver or gs._resolve_operating_point_config

    model_cfg = config["model"]
    raw_path = _resolve_model_path(
        model_cfg["raw"],
        config_path=config_path,
        uqgrid_root=uqgrid_root,
    )
    dyr_path = _resolve_model_path(
        model_cfg["dyr"],
        config_path=config_path,
        uqgrid_root=uqgrid_root,
    )
    pert_cfg = config.get("perturbation", {}) or {}
    op_cfg = dict(op_config_resolver(config.get("operating_point", {})))
    if "max_attempts_per_scenario" in op_cfg:
        op_cfg["max_attempts_per_scenario"] = min(
            int(op_cfg["max_attempts_per_scenario"]),
            max(1, int(remaining_attempts)),
        )

    operating_point_id = str(uuid.uuid4())
    scenario = {
        "sample_idx": int(sample_idx),
        "operating_point_id": operating_point_id,
        "accepted_operating_point_index": int(accepted_operating_point_index),
    }
    records: list[Mapping[str, Any]] = []
    # Use source_seed for sample generation if requested, otherwise use default 1234
    effective_global_seed = source_seed if use_source_seed_for_samples else 1234
    prep = candidate_func(
        str(raw_path),
        str(dyr_path),
        scenario,
        operating_point_id,
        noise_type=pert_cfg.get("load_noise_type", config.get("noise_type", "normal")),
        noise_var=pert_cfg.get("load_noise_var", config.get("noise_var", 0.1)),
        global_seed=effective_global_seed,
        balance_generation=pert_cfg.get("balance_generation", True),
        perturb_loads=pert_cfg.get("perturb_loads", True),
        perturb_gens=pert_cfg.get("perturb_gens", True),
        load_noise_type=pert_cfg.get("load_noise_type"),
        gen_noise_type=pert_cfg.get("gen_noise_type"),
        load_noise_var=pert_cfg.get("load_noise_var"),
        gen_noise_var=pert_cfg.get("gen_noise_var"),
        keep_power_factor=pert_cfg.get("keep_power_factor", True),
        clamp_gens=pert_cfg.get("clamp_gens", True),
        load_scale=pert_cfg.get("load_scale", 1.0),
        load_mean_shift=pert_cfg.get("load_mean_shift", 0.0),
        generation_dispatch_init=pert_cfg.get("generation_dispatch_init", "perturbed"),
        operating_point_config=op_cfg,
    )
    records.extend(prep.get("diagnostics_attempts") or [])
    prep_diag = prep.get("diagnostics") or {}
    candidate_attempts = int(prep_diag.get("attempts") or max(1, len(records)))
    group_base = {
        "record_type": "operating_point_group",
        "sample_idx": int(sample_idx),
        "operating_point_id": operating_point_id,
        "accepted_operating_point_index": int(accepted_operating_point_index),
        "target_accepted_scenarios": int(target_accepted_scenarios),
        "max_total_attempts": int(max_total_attempts),
        "candidate_attempts": candidate_attempts,
        "pre_acopf_attempts": prep_diag.get("attempts"),
        "pre_acopf_pf_residual": prep_diag.get("pf_residual"),
        "initialization_source": "uqgrid_pf",
        "acopf_feasible": False,
    }

    if prep.get("rejected") or not prep.get("operating_point"):
        record = {
            **prep_diag,
            **group_base,
            "accepted": False,
            "reject_stage": "pre_pf",
            "reject_reason": prep_diag.get("reject_reason", "operating_point_rejected"),
            "faults_required": 0,
            "faults_successful": 0,
        }
        records.append(record)
        return {
            "success": False,
            "accepted": False,
            "records": records,
            "sample_idx": int(sample_idx),
            "operating_point_id": operating_point_id,
            "accepted_operating_point_index": int(accepted_operating_point_index),
            "candidate_attempts": candidate_attempts,
            "reject_stage": "pre_pf",
            "reject_reason": record["reject_reason"],
            "case_dir": None,
            "initialization_source": "uqgrid_pf",
            "acopf_feasible": False,
        }

    operating_point = dict(prep["operating_point"])
    operating_point["operating_point_id"] = operating_point_id
    operating_point["accepted_operating_point_index"] = int(accepted_operating_point_index)
    pf_summary = dict(pf_validator_func(
        raw_path=raw_path, dyr_path=dyr_path, source="uqgrid_pf",
        operating_point=operating_point,
        pf_residual_tol=float(op_cfg.get("pf_residual_tol", 1e-8)),
        integration_config=_integration_config_from_config(config),
        output_dir=output_dir, sample_idx=sample_idx,
        operating_point_id=operating_point_id, verbose=pf_verbose,
    ))
    records.append(pf_summary)
    handoff = {key: pf_summary.get(key) for key in ("handoff_report_path", "handoff_summary")}
    records.append(
        {
            **group_base,
            **handoff,
            "record_type": "uqgrid_pf_initialization" if pf_summary.get("success") else "operating_point_group",
            "accepted": bool(pf_summary.get("success")),
            "reject_reason": pf_summary.get("reject_reason"),
            "reject_stage": pf_summary.get("reject_stage"),
        }
    )
    return {
        "success": bool(pf_summary.get("success")),
        "accepted": bool(pf_summary.get("success")),
        "reject_reason": pf_summary.get("reject_reason"),
        "reject_stage": pf_summary.get("reject_stage"),
        **handoff,
        "records": records,
        "config": config,
        "raw_path": raw_path,
        "dyr_path": dyr_path,
        "operating_point": operating_point,
        "sample_idx": int(sample_idx),
        "operating_point_id": operating_point_id,
        "accepted_operating_point_index": int(accepted_operating_point_index),
        "candidate_attempts": candidate_attempts,
        "pre_acopf_attempts": prep_diag.get("attempts"),
        "pre_acopf_pf_residual": prep_diag.get("pf_residual"),
        "case_dir": None,
        "initialization_source": "uqgrid_pf",
        "acopf_feasible": False,
    }


def prepare_acopf_candidate_context(
    *,
    config_path: str | Path,
    output_dir: str | Path,
    acopf_config: AcopfInitializationConfig,
    sample_idx: int,
    accepted_operating_point_index: int,
    target_accepted_scenarios: int,
    max_total_attempts: int,
    remaining_attempts: int,
    source_seed: int | None = None,
    uqgrid_root: str | Path | None = None,
    pf_verbose: bool = False,
    use_source_seed_for_samples: bool = False,
    accepted_acopf_count: int = 0,
    case_root: str = "acopf_cases",
    candidate_func: Callable[..., Mapping[str, Any]] | None = None,
    op_config_resolver: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    acopf_runner_func: Callable[..., Mapping[str, Any]] = run_exajugo_acopf,
    pf_validator_func: Callable[..., Mapping[str, Any]] = validate_acopf_power_flow,
) -> dict[str, Any]:
    """Prepare one PF-screened candidate and ACOPF-initialized UQGrid context."""
    if source_seed is None:
        source_seed = acopf_config.source_seed
    config_path = Path(config_path).expanduser()
    config = _load_json_config(config_path)
    if candidate_func is None or op_config_resolver is None:
        gs = _load_generate_scenarios_module()
        candidate_func = candidate_func or gs._prepare_operating_point_candidate
        op_config_resolver = op_config_resolver or gs._resolve_operating_point_config

    model_cfg = config["model"]
    raw_path = _resolve_model_path(
        model_cfg["raw"],
        config_path=config_path,
        uqgrid_root=uqgrid_root,
    )
    dyr_path = _resolve_model_path(
        model_cfg["dyr"],
        config_path=config_path,
        uqgrid_root=uqgrid_root,
    )
    pert_cfg = config.get("perturbation", {}) or {}
    op_cfg = dict(op_config_resolver(config.get("operating_point", {})))
    if "max_attempts_per_scenario" in op_cfg:
        op_cfg["max_attempts_per_scenario"] = min(
            int(op_cfg["max_attempts_per_scenario"]),
            max(1, int(remaining_attempts)),
        )

    operating_point_id = str(uuid.uuid4())
    scenario = {
        "sample_idx": int(sample_idx),
        "operating_point_id": operating_point_id,
        "accepted_operating_point_index": int(accepted_operating_point_index),
    }
    records: list[Mapping[str, Any]] = []
    # Use source_seed for sample generation if requested, otherwise use default 1234
    effective_global_seed = source_seed if use_source_seed_for_samples else 1234
    prep = candidate_func(
        str(raw_path),
        str(dyr_path),
        scenario,
        operating_point_id,
        noise_type=pert_cfg.get("load_noise_type", config.get("noise_type", "normal")),
        noise_var=pert_cfg.get("load_noise_var", config.get("noise_var", 0.1)),
        global_seed=effective_global_seed,
        balance_generation=pert_cfg.get("balance_generation", True),
        perturb_loads=pert_cfg.get("perturb_loads", True),
        perturb_gens=pert_cfg.get("perturb_gens", True),
        load_noise_type=pert_cfg.get("load_noise_type"),
        gen_noise_type=pert_cfg.get("gen_noise_type"),
        load_noise_var=pert_cfg.get("load_noise_var"),
        gen_noise_var=pert_cfg.get("gen_noise_var"),
        keep_power_factor=pert_cfg.get("keep_power_factor", True),
        clamp_gens=pert_cfg.get("clamp_gens", True),
        load_scale=pert_cfg.get("load_scale", 1.0),
        load_mean_shift=pert_cfg.get("load_mean_shift", 0.0),
        generation_dispatch_init=pert_cfg.get("generation_dispatch_init", "perturbed"),
        operating_point_config=op_cfg,
    )
    records.extend(prep.get("diagnostics_attempts") or [])
    prep_diag = prep.get("diagnostics") or {}
    candidate_attempts = int(prep_diag.get("attempts") or max(1, len(records)))
    group_base = {
        "record_type": "operating_point_group",
        "sample_idx": int(sample_idx),
        "operating_point_id": operating_point_id,
        "accepted_operating_point_index": int(accepted_operating_point_index),
        "target_accepted_scenarios": int(target_accepted_scenarios),
        "max_total_attempts": int(max_total_attempts),
        "candidate_attempts": candidate_attempts,
        "pre_acopf_attempts": prep_diag.get("attempts"),
        "pre_acopf_pf_residual": prep_diag.get("pf_residual"),
        "initialization_source": "acopf",
        "acopf_feasible": False,
    }

    if prep.get("rejected") or not prep.get("operating_point"):
        record = {
            **prep_diag,
            **group_base,
            "accepted": False,
            "reject_stage": "pre_pf",
            "reject_reason": prep_diag.get("reject_reason", "operating_point_rejected"),
            "faults_required": 0,
            "faults_successful": 0,
        }
        records.append(record)
        return {
            "success": False,
            "accepted": False,
            "records": records,
            "sample_idx": int(sample_idx),
            "operating_point_id": operating_point_id,
            "accepted_operating_point_index": int(accepted_operating_point_index),
            "candidate_attempts": candidate_attempts,
            "reject_stage": "pre_pf",
            "reject_reason": record["reject_reason"],
            "case_dir": None,
            "initialization_source": "acopf",
            "acopf_feasible": False,
        }

    operating_point = dict(prep["operating_point"])
    operating_point["operating_point_id"] = operating_point_id
    operating_point["accepted_operating_point_index"] = int(accepted_operating_point_index)
    case_info = write_exajugo_smoke_case(
        output_dir,
        sample_idx=int(sample_idx),
        acopf_config=acopf_config,
        operating_point=operating_point,
        metadata={"raw_path": str(raw_path), "dyr_path": str(dyr_path)},
        case_root=case_root,
    )
    acopf_result = dict(acopf_runner_func(
        case_info["case_dir"], acopf_config, **_acopf_draw(source_seed, sample_idx, accepted_acopf_count)
    ))
    records.append(acopf_result)
    if not acopf_result.get("success"):
        records.append(
            {
                **group_base,
                "accepted": False,
                "reject_stage": "acopf",
                "reject_reason": acopf_result.get("reject_reason", "acopf_failed"),
                "case_dir": case_info["case_dir"],
                "faults_required": 0,
                "faults_successful": 0,
            }
        )
        return {
            "success": False,
            "accepted": False,
            "records": records,
            "sample_idx": int(sample_idx),
            "operating_point_id": operating_point_id,
            "accepted_operating_point_index": int(accepted_operating_point_index),
            "candidate_attempts": candidate_attempts,
            "reject_stage": "acopf",
            "reject_reason": acopf_result.get("reject_reason", "acopf_failed"),
            "case_dir": case_info["case_dir"],
            "initialization_source": "acopf",
            "acopf_feasible": False,
        }

    pf_summary = dict(
        pf_validator_func(
            raw_path=raw_path,
            dyr_path=dyr_path,
            basecase_path=acopf_result["basecase_path"],
            acopf_iteration=acopf_result.get("acopf_iteration"),
            slack_redistribution_cap_mw=acopf_config.slack_redistribution_cap_mw,
            case_raw_path=case_info["case_raw"],
            pf_residual_tol=float(op_cfg.get("pf_residual_tol", 1e-8)),
            integration_config=_integration_config_from_config(config),
            output_dir=output_dir,
            sample_idx=sample_idx,
            operating_point_id=operating_point_id,
            verbose=pf_verbose,
        )
    )
    records.append(pf_summary)
    handoff = {key: pf_summary.get(key) for key in ("handoff_report_path", "handoff_summary")}
    group_base.update(handoff)
    if not pf_summary.get("success"):
        records.append(
            {
                **group_base,
                "accepted": False,
                "reject_stage": "post_acopf_pf",
                "reject_reason": pf_summary.get("reject_reason", "post_acopf_pf_failed"),
                "case_dir": case_info["case_dir"],
                "basecase_path": acopf_result.get("basecase_path"),
                "faults_required": 0,
                "faults_successful": 0,
            }
        )
        return {
            "success": False,
            "accepted": False,
            "records": records,
            "sample_idx": int(sample_idx),
            "operating_point_id": operating_point_id,
            "accepted_operating_point_index": int(accepted_operating_point_index),
            "candidate_attempts": candidate_attempts,
            "reject_stage": "post_acopf_pf",
            "reject_reason": pf_summary.get("reject_reason", "post_acopf_pf_failed"),
            **handoff,
            "case_dir": case_info["case_dir"],
            "initialization_source": "acopf",
            "acopf_feasible": False,
        }

    try:
        replay_path = Path(pf_summary.get("replay_basecase_path", acopf_result["basecase_path"]))
        parsed = parse_exajugo_basecase(replay_path, raw_path=case_info["case_raw"])
    except Exception as exc:
        records.append(
            {
                **group_base,
                "accepted": False,
                "reject_stage": "basecase_parse",
                "reject_reason": "basecase_parse_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "case_dir": case_info["case_dir"],
                "basecase_path": acopf_result.get("basecase_path"),
                "faults_required": 0,
                "faults_successful": 0,
            }
        )
        return {
            "success": False,
            "accepted": False,
            "records": records,
            "sample_idx": int(sample_idx),
            "operating_point_id": operating_point_id,
            "accepted_operating_point_index": int(accepted_operating_point_index),
            "candidate_attempts": candidate_attempts,
            "reject_stage": "basecase_parse",
            "reject_reason": "basecase_parse_failed",
            "case_dir": case_info["case_dir"],
            **handoff,
            "initialization_source": "acopf",
            "acopf_feasible": False,
        }

    return {
        "success": True,
        "accepted": True,
        "records": records,
        "config": config,
        "raw_path": raw_path,
        "dyr_path": dyr_path,
        "case_dir": Path(case_info["case_dir"]),
        "case_raw_path": Path(case_info["case_raw"]),
        "basecase_path": replay_path,
        "parsed_basecase": parsed,
        "post_acopf_pf_validation": pf_summary,
        "sample_idx": int(sample_idx),
        **handoff,
        "operating_point_id": operating_point_id,
        "accepted_operating_point_index": int(accepted_operating_point_index),
        "candidate_attempts": candidate_attempts,
        "pre_acopf_attempts": prep_diag.get("attempts"),
        "pre_acopf_pf_residual": prep_diag.get("pf_residual"),
        "base_mva": float(pf_summary.get("base_mva", 100.0)),
        "initialization_source": "acopf",
        "acopf_feasible": True,
    }


def _probml_output_paths(output_dir: str | Path, basename: str) -> tuple[Path, Path]:
    base = Path(basename).expanduser()
    if not base.is_absolute():
        base = Path(output_dir).expanduser() / base
    return (
        base.with_name(f"{base.name}_final.npz"),
        base.with_name(f"{base.name}_min.npz"),
    )


def build_fault_replay_tasks(
    *,
    sample_idx: int,
    operating_point_id: str,
    accepted_operating_point_index: int,
    fault_locations: Sequence[int],
    fault_impedances: Sequence[float],
) -> list[FaultReplayTask]:
    tasks = []
    for loc_idx, fault_location in enumerate(fault_locations):
        for imp_idx, fault_impedance in enumerate(fault_impedances):
            scenario_id = (
                f"sample_{int(sample_idx)}_fault_{int(fault_location)}_imp_{imp_idx}"
            )
            tasks.append(
                FaultReplayTask(
                    sample_idx=int(sample_idx),
                    operating_point_id=str(operating_point_id),
                    accepted_operating_point_index=int(accepted_operating_point_index),
                    fault_location=int(fault_location),
                    fault_impedance=float(fault_impedance),
                    fault_location_index=int(loc_idx),
                    fault_impedance_index=int(imp_idx),
                    scenario_id=scenario_id,
                )
            )
    return tasks


def run_fault_replay_tasks(
    tasks: Sequence[FaultReplayTask],
    context: Mapping[str, Any],
    *,
    n_jobs: int,
    parallel_timeout_s: float = 600.0,
    worker_func: Callable[[FaultReplayTask, Mapping[str, Any]], dict[str, Any]] = replay_acopf_fault_task,
) -> list[dict[str, Any]]:
    effective_n_jobs = _effective_n_jobs(n_jobs, len(tasks))
    if effective_n_jobs <= 1:
        return [worker_func(task, context) for task in tasks]
    return Parallel(n_jobs=effective_n_jobs, backend="loky", timeout=parallel_timeout_s)(
        delayed(worker_func)(task, context) for task in tasks
    )


def append_probml_outputs_from_row(
    *,
    output_dir: str | Path,
    probml_basename: str,
    X_row: np.ndarray,
    n_gen: int,
    n_load: int,
    sample_idx: int,
    fault_locations: Sequence[int],
    fault_impedances: Sequence[float],
    fault_results: Sequence[Mapping[str, Any]],
    initialization_source: str,
    acopf_feasible: bool,
    integration_contract: Mapping[str, Any] | None = None,
    refuse_existing: bool = False,
) -> dict[str, Any]:
    final_path, min_path = _probml_output_paths(output_dir, probml_basename)
    if refuse_existing and (final_path.exists() or min_path.exists()):
        raise FileExistsError(
            "Refusing to append; remove existing NPZ files, use a fresh basename, or resume explicitly"
        )

    y_shape = (len(fault_locations), len(fault_impedances))
    Y_final = np.empty(y_shape, dtype=np.float64)
    Y_min = np.empty(y_shape, dtype=np.float64)
    scenario_ids = np.empty(y_shape, dtype=object)

    for result in fault_results:
        if not result.get("accepted"):
            raise RuntimeError("Cannot write ProbML outputs with failed fault results")
        loc_idx = int(result["fault_location_index"])
        imp_idx = int(result["fault_impedance_index"])
        Y_final[loc_idx, imp_idx] = float(result["tsi_final"])
        Y_min[loc_idx, imp_idx] = float(result["tsi_min"])
        scenario_ids[loc_idx, imp_idx] = str(result["scenario_id"])

    final_payload = append_probml_dataset_row(
        final_path,
        X_row=X_row,
        Y_row=Y_final,
        sample_idx=int(sample_idx),
        fault_locations=fault_locations,
        fault_impedances=fault_impedances,
        scenario_ids_row=scenario_ids,
        n_gen=n_gen,
        n_load=n_load,
        tsi_mode="final",
        initialization_source=initialization_source,
        acopf_feasible=acopf_feasible,
        integration_contract=integration_contract,
    )
    min_payload = append_probml_dataset_row(
        min_path,
        X_row=X_row,
        Y_row=Y_min,
        sample_idx=int(sample_idx),
        fault_locations=fault_locations,
        fault_impedances=fault_impedances,
        scenario_ids_row=scenario_ids,
        n_gen=n_gen,
        n_load=n_load,
        tsi_mode="min",
        initialization_source=initialization_source,
        acopf_feasible=acopf_feasible,
        integration_contract=integration_contract,
    )
    return {
        "final_path": str(final_path),
        "min_path": str(min_path),
        "X_shape": tuple(int(v) for v in final_payload["X"].shape),
        "X_flat_shape": tuple(int(v) for v in final_payload["X_flat"].shape),
        "Y_final_shape": tuple(int(v) for v in final_payload["Y"].shape),
        "Y_min_shape": tuple(int(v) for v in min_payload["Y"].shape),
        "n_gen": n_gen,
        "n_load": n_load,
        "initialization_source": str(initialization_source),
        "acopf_feasible": bool(acopf_feasible),
        "integration_contract": (
            None
            if integration_contract is None
            else _normalize_integration_contract(integration_contract)
        ),
    }


def append_acopf_probml_outputs(
    *,
    output_dir: str | Path,
    probml_basename: str,
    parsed_basecase: ParsedExaJuGOBasecase,
    base_mva: float,
    sample_idx: int,
    fault_locations: Sequence[int],
    fault_impedances: Sequence[float],
    fault_results: Sequence[Mapping[str, Any]],
    integration_contract: Mapping[str, Any] | None = None,
    refuse_existing: bool = False,
) -> dict[str, Any]:
    X_row = build_acopf_probml_x(parsed_basecase, base_mva)
    return append_probml_outputs_from_row(
        output_dir=output_dir,
        probml_basename=probml_basename,
        X_row=X_row,
        n_gen=int(np.count_nonzero(parsed_basecase.nonzero_gen_mask)),
        n_load=int(parsed_basecase.load_bus_ids.size),
        sample_idx=sample_idx,
        fault_locations=fault_locations,
        fault_impedances=fault_impedances,
        fault_results=fault_results,
        initialization_source="acopf",
        acopf_feasible=True,
        integration_contract=integration_contract,
        refuse_existing=refuse_existing,
    )


def append_uqgrid_probml_outputs(
    *,
    output_dir: str | Path,
    probml_basename: str,
    operating_point: Mapping[str, Any],
    sample_idx: int,
    fault_locations: Sequence[int],
    fault_impedances: Sequence[float],
    fault_results: Sequence[Mapping[str, Any]],
    integration_contract: Mapping[str, Any] | None = None,
    refuse_existing: bool = False,
) -> dict[str, Any]:
    X_row = build_uqgrid_probml_x(operating_point)
    return append_probml_outputs_from_row(
        output_dir=output_dir,
        probml_basename=probml_basename,
        X_row=X_row,
        n_gen=len(np.asarray(operating_point["p_gen_scaled"]).reshape(-1)),
        n_load=len(np.asarray(operating_point["p_load_scaled"]).reshape(-1)),
        sample_idx=sample_idx,
        fault_locations=fault_locations,
        fault_impedances=fault_impedances,
        fault_results=fault_results,
        initialization_source="uqgrid_pf",
        acopf_feasible=False,
        integration_contract=integration_contract,
        refuse_existing=refuse_existing,
    )


def write_stage3_probml_outputs(
    *,
    output_dir: str | Path,
    probml_basename: str,
    parsed_basecase: ParsedExaJuGOBasecase,
    base_mva: float,
    sample_idx: int,
    fault_locations: Sequence[int],
    fault_impedances: Sequence[float],
    fault_results: Sequence[Mapping[str, Any]],
    integration_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return append_acopf_probml_outputs(
        output_dir=output_dir,
        probml_basename=probml_basename,
        parsed_basecase=parsed_basecase,
        base_mva=base_mva,
        sample_idx=sample_idx,
        fault_locations=fault_locations,
        fault_impedances=fault_impedances,
        fault_results=fault_results,
        integration_contract=integration_contract,
        refuse_existing=True,
    )


def _stage3_progress(
    *,
    accepted: bool,
    sample_idx: int,
    reject_reason: str | None = None,
    records_written: int = 0,
    fault_samples_completed: int = 0,
    probml_outputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    progress = {
        "stage": "stage_3_replay_smoke",
        "target_accepted_scenarios": 1,
        "accepted_count": 1 if accepted else 0,
        "next_sample_idx": int(sample_idx) + (1 if accepted else 0),
        "last_sample_idx": int(sample_idx),
        "accepted": bool(accepted),
        "reject_reason": reject_reason,
        "diagnostic_records": int(records_written),
        "fault_samples_completed": int(fault_samples_completed),
    }
    if probml_outputs:
        progress["probml_outputs"] = dict(probml_outputs)
    return progress


def run_acopf_replay_smoke(
    *,
    config_path: str | Path,
    output_dir: str | Path,
    acopf_config: AcopfInitializationConfig,
    target_accepted_scenarios: int = 1,
    sample_idx_start: int = 0,
    uqgrid_root: str | Path | None = None,
    pf_verbose: bool = False,
    use_source_seed_for_samples: bool = False,
    fault_locations: Sequence[int] | str | None = None,
    fault_impedances: Sequence[float] | str | None = None,
    n_jobs: int | None = None,
    parallel_timeout_s: float = 600.0,
    probml_basename: str | None = None,
    keep_fault_histories: bool = False,
    debug_tracebacks: bool = False,
    acopf_context_func: Callable[..., Mapping[str, Any]] = prepare_acopf_replay_context,
    state_metadata_func: Callable[..., Mapping[str, Any]] = export_delta_state_metadata,
    fault_runner_func: Callable[..., Sequence[Mapping[str, Any]]] = run_fault_replay_tasks,
) -> dict[str, Any]:
    """Run one ACOPF-initialized OP, a small replay set, and one NPZ row."""
    if int(target_accepted_scenarios) != 1:
        raise ValueError("Replay smoke mode supports exactly one accepted scenario")
    output_dir = Path(output_dir).expanduser()
    config = _load_json_config(config_path)
    fault_locations_list = parse_int_list(fault_locations, default=[142, 143])
    fault_impedances_list = parse_float_list(
        fault_impedances,
        default=(config.get("scenarios", {}) or {}).get("fault_impedances", [1e-4]),
    )
    if not fault_locations_list or not fault_impedances_list:
        raise ValueError("Replay smoke mode requires at least one fault location and impedance")

    basename = probml_basename or _default_probml_basename(config, smoke=True)
    final_path, min_path = _probml_output_paths(output_dir, basename)
    if final_path.exists() or min_path.exists():
        raise FileExistsError(
            f"Replay smoke refuses to append to existing NPZ files: {final_path}, {min_path}"
        )

    requested_n_jobs = (
        int(n_jobs)
        if n_jobs is not None
        else int((config.get("execution", {}) or {}).get("n_jobs", len(fault_locations_list)))
    )
    task_count = len(fault_locations_list) * len(fault_impedances_list)
    effective_n_jobs = _effective_n_jobs(requested_n_jobs, task_count)

    context = dict(
        acopf_context_func(
            config_path=config_path,
            output_dir=output_dir,
            acopf_config=acopf_config,
            target_accepted_scenarios=target_accepted_scenarios,
            sample_idx_start=sample_idx_start,
            uqgrid_root=uqgrid_root,
            pf_verbose=pf_verbose,
            use_source_seed_for_samples=use_source_seed_for_samples,
        )
    )
    records = list(context.get("records", []))
    handoff = {key: context.get(key) for key in ("handoff_report_path", "handoff_summary")}
    sample_idx = int(context.get("sample_idx", sample_idx_start))
    if not context.get("accepted"):
        progress = _stage3_progress(
            accepted=False,
            sample_idx=sample_idx,
            reject_reason=str(context.get("reject_reason", "acopf_smoke_failed")),
            records_written=len(records),
        )
        _write_smoke_diagnostics(output_dir, progress=progress, records=records)
        return progress

    try:
        state_info = dict(
            state_metadata_func(
                raw_path=context["raw_path"],
                dyr_path=context["dyr_path"],
                output_path=output_dir / "state_metadata.json",
            )
        )
    except Exception as exc:
        record = {
            "record_type": "state_metadata",
            "accepted": False,
            "reject_reason": "state_metadata_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        records.append(record)
        progress = _stage3_progress(
            accepted=False,
            sample_idx=sample_idx,
            reject_reason="state_metadata_failed",
            records_written=len(records),
        )
        _write_smoke_diagnostics(output_dir, progress=progress, records=records)
        return progress

    tasks = build_fault_replay_tasks(
        sample_idx=sample_idx,
        operating_point_id=str(context["operating_point_id"]),
        accepted_operating_point_index=int(context["accepted_operating_point_index"]),
        fault_locations=fault_locations_list,
        fault_impedances=fault_impedances_list,
    )
    replay_context = {
        "raw_path": str(context["raw_path"]),
        "dyr_path": str(context["dyr_path"]),
        "basecase_path": str(context["basecase_path"]),
        "case_raw_path": str(context["case_raw_path"]),
        "integration_config": _integration_config_from_config(config),
        "delta_state_indices": list(state_info["delta_state_indices"]),
        "keep_fault_histories": bool(keep_fault_histories),
        "history_dir": str(output_dir / "fault_histories"),
        "debug_tracebacks": bool(debug_tracebacks),
    }
    try:
        fault_results = list(
            fault_runner_func(
                tasks,
                replay_context,
                n_jobs=effective_n_jobs,
                parallel_timeout_s=float(parallel_timeout_s),
            )
        )
    except Exception as exc:
        record = {
            "record_type": "fault_scenario_group",
            **handoff,
            "accepted": False,
            "reject_reason": "dynamic_fault_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        records.append(record)
        progress = _stage3_progress(
            accepted=False,
            sample_idx=sample_idx,
            reject_reason="dynamic_fault_failed",
            records_written=len(records),
        )
        _write_smoke_diagnostics(output_dir, progress=progress, records=records)
        return progress

    for result in fault_results:
        for key in ("handoff_report_path", "handoff_summary"):
            result[key] = context.get(key)
    records.extend(fault_results)
    failed, failure_counts, group_reject_reason = _fault_group_failure_summary(
        fault_results,
        expected_count=task_count,
    )
    if len(fault_results) != task_count or failed:
        faults_successful = sum(
            1 for result in fault_results if result.get("accepted")
        )
        group_record = {
            "record_type": "operating_point_group",
            "sample_idx": sample_idx,
            "accepted": False,
            "reject_reason": group_reject_reason,
            "faults_required": task_count,
            "faults_successful": faults_successful,
            "fault_failure_reasons": failure_counts,
            **handoff,
        }
        records.append(group_record)
        progress = _stage3_progress(
            accepted=False,
            sample_idx=sample_idx,
            reject_reason=group_reject_reason,
            records_written=len(records),
            fault_samples_completed=faults_successful,
        )
        _write_smoke_diagnostics(output_dir, progress=progress, records=records)
        return progress

    probml_outputs = write_stage3_probml_outputs(
        output_dir=output_dir,
        probml_basename=basename,
        parsed_basecase=context["parsed_basecase"],
        base_mva=float(context["base_mva"]),
        sample_idx=sample_idx,
        fault_locations=fault_locations_list,
        fault_impedances=fault_impedances_list,
        fault_results=fault_results,
        integration_contract=_integration_contract_from_config(config),
    )
    final_tsi_values = np.asarray([result["tsi_final"] for result in fault_results], dtype=float)
    min_tsi_values = np.asarray([result["tsi_min"] for result in fault_results], dtype=float)
    group_record = {
        "record_type": "operating_point_group",
        "sample_idx": sample_idx,
        "operating_point_id": context["operating_point_id"],
        "accepted_operating_point_index": context["accepted_operating_point_index"],
        "accepted": True,
        "reject_reason": None,
        "faults_required": task_count,
        "faults_successful": task_count,
        "effective_n_jobs": effective_n_jobs,
        "final_tsi_min": float(np.nanmin(final_tsi_values)),
        "final_tsi_num_unstable": int(np.sum(final_tsi_values <= 0.0)),
        "min_tsi_min": float(np.nanmin(min_tsi_values)),
        "min_tsi_num_unstable": int(np.sum(min_tsi_values <= 0.0)),
        "probml_outputs": probml_outputs,
        **handoff,
    }
    records.append(group_record)
    progress = _stage3_progress(
        accepted=True,
        sample_idx=sample_idx,
        records_written=len(records),
        fault_samples_completed=task_count,
        probml_outputs=probml_outputs,
    )
    _write_smoke_diagnostics(output_dir, progress=progress, records=records)
    return progress


def _read_json_file(path: str | Path, default: Any) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _production_state_paths(output_dir: str | Path) -> dict[str, Path]:
    output_dir = Path(output_dir).expanduser()
    return {
        "progress": output_dir / "acopf_init_progress.json",
        "diagnostics": output_dir / "acopf_init_diagnostics.jsonl",
        "diagnostics_summary": output_dir / "acopf_init_diagnostics_summary.json",
        "scenario_metadata": output_dir / "scenario_metadata.json",
        "simulation_log": output_dir / "simulation_log.json",
        "state_metadata": output_dir / "state_metadata.json",
    }


def _npz_shapes(path: Path) -> dict[str, tuple[int, ...]] | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=True) as data:
        return {key: tuple(int(v) for v in data[key].shape) for key in data.files}


def _npz_source_counts(path: Path | None) -> dict[str, int]:
    if path is None or not path.exists():
        return {}
    with np.load(path, allow_pickle=True) as data:
        row_count = int(data["Y"].shape[0]) if "Y" in data else 0
        if "initialization_source" not in data:
            return {"acopf": row_count} if row_count else {}
        counts: dict[str, int] = {}
        for source in np.asarray(data["initialization_source"], dtype=object).reshape(-1):
            key = str(source)
            counts[key] = counts.get(key, 0) + 1
        return counts


def _infer_status_paths(
    output_dir: str | Path,
    *,
    probml_basename: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[Path | None, Path | None]:
    output_dir = Path(output_dir).expanduser()
    if probml_basename is not None:
        return _probml_output_paths(output_dir, probml_basename)
    if config is not None:
        return _probml_output_paths(output_dir, _default_probml_basename(config))
    final_candidates = sorted(output_dir.glob("*_final.npz"))
    if len(final_candidates) != 1:
        return None, None
    final_path = final_candidates[0]
    suffix = "_final.npz"
    min_path = final_path.with_name(final_path.name[: -len(suffix)] + "_min.npz")
    return final_path, min_path


def read_acopf_production_status(
    *,
    output_dir: str | Path,
    probml_basename: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read production output state without running candidate, ACOPF, or replay code."""
    output_dir = Path(output_dir).expanduser()
    state_paths = _production_state_paths(output_dir)
    final_path, min_path = _infer_status_paths(
        output_dir,
        probml_basename=probml_basename,
        config=config,
    )
    progress = _read_json_file(state_paths["progress"], {})
    summary = _read_json_file(state_paths["diagnostics_summary"], {})
    simulation_log = _read_json_file(state_paths["simulation_log"], {})
    scenario_metadata = _read_json_file(state_paths["scenario_metadata"], {})

    resume: dict[str, Any] = {}
    resume_error = None
    if final_path is not None and min_path is not None:
        try:
            resume = validate_probml_resume_pair(final_path, min_path)
        except Exception as exc:
            resume_error = f"{type(exc).__name__}: {exc}"

    return {
        "stage": progress.get("stage", "stage_4_production"),
        "accepted_count": int(progress.get("accepted_count", resume.get("accepted_count", 0))),
        "next_sample_idx": int(
            progress.get("next_sample_idx", resume.get("next_sample_idx", 0))
        ),
        "target_accepted_scenarios": progress.get("target_accepted_scenarios"),
        "fault_rows_completed": len(simulation_log),
        "scenario_metadata_rows": len(scenario_metadata),
        "initialization_source_counts": progress.get(
            "initialization_source_counts",
            _npz_source_counts(final_path),
        ),
        "reject_reason_counts": summary.get("reject_reason_counts", {}),
        "latest_row_paths": {
            "final": None if final_path is None else str(final_path),
            "min": None if min_path is None else str(min_path),
        },
        "npz_shapes": {
            "final": None if final_path is None else _npz_shapes(final_path),
            "min": None if min_path is None else _npz_shapes(min_path),
        },
        "integration_contract": progress.get(
            "integration_contract",
            resume.get("integration_contract"),
        ),
        "sampling_config": progress.get("sampling_config"),
        "handoff_correctness_version": progress.get("handoff_correctness_version"),
        "resume_error": resume_error,
        "progress_path": str(state_paths["progress"]),
        "diagnostics_path": str(state_paths["diagnostics"]),
    }


def _production_progress(
    *,
    target_accepted_scenarios: int,
    accepted_count: int,
    next_sample_idx: int,
    last_sample_idx: int | None,
    total_candidate_attempts: int,
    max_total_attempts: int,
    records_written: int,
    fault_rows_completed: int,
    probml_outputs: Mapping[str, Any] | None = None,
    reject_reason: str | None = None,
    source_counts: Mapping[str, int] | None = None,
    integration_contract: Mapping[str, Any] | None = None,
    sampling_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    progress = {
        "stage": "stage_4_production",
        "handoff_correctness_version": _HANDOFF_CORRECTNESS_VERSION,
        "target_accepted_scenarios": int(target_accepted_scenarios),
        "accepted_count": int(accepted_count),
        "next_sample_idx": int(next_sample_idx),
        "last_sample_idx": None if last_sample_idx is None else int(last_sample_idx),
        "total_candidate_attempts": int(total_candidate_attempts),
        "max_total_attempts": int(max_total_attempts),
        "diagnostic_records": int(records_written),
        "fault_rows_completed": int(fault_rows_completed),
        "initialization_source_counts": {
            str(key): int(value) for key, value in (source_counts or {}).items()
        },
        "completed": int(accepted_count) >= int(target_accepted_scenarios),
        "attempts_exhausted": int(total_candidate_attempts) >= int(max_total_attempts),
        "reject_reason": reject_reason,
    }
    if probml_outputs:
        progress["probml_outputs"] = dict(probml_outputs)
    if integration_contract is not None:
        progress["integration_contract"] = _normalize_integration_contract(
            integration_contract
        )
    if sampling_config is not None:
        progress["sampling_config"] = dict(sampling_config)
    return progress


def _write_production_state(
    output_dir: str | Path,
    *,
    progress: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    scenario_metadata: Mapping[str, Any],
    simulation_log: Mapping[str, Any],
) -> None:
    state_paths = _production_state_paths(output_dir)
    _write_json(state_paths["progress"], progress)
    _write_jsonl(state_paths["diagnostics"], records)
    _write_json(state_paths["diagnostics_summary"], _summarize_smoke_records(records))
    _write_json(state_paths["scenario_metadata"], scenario_metadata)
    _write_json(state_paths["simulation_log"], simulation_log)


def _next_sample_after_rejections(
    next_from_npz: int, records: Sequence[Mapping[str, Any]]
) -> int:
    """Advance only over a documented, consecutive tail of rejected proposals."""
    selections = [
        int(r["sample_idx"]) for r in records
        if r.get("record_type") == "initialization_source_selection"
        and int(r["sample_idx"]) >= next_from_npz
    ]
    groups = [
        r for r in records if r.get("record_type") == "operating_point_group"
        and int(r["sample_idx"]) >= next_from_npz
    ]
    if not selections and not groups:
        return next_from_npz
    # With no accepted row yet, the run may have started at a nonzero sample index.
    start = selections[0] if next_from_npz == 0 and selections else next_from_npz
    if (selections != list(range(start, start + len(selections)))
            or selections != [int(r["sample_idx"]) for r in groups]
            or any(r.get("accepted") is not False for r in groups)):
        raise ValueError("Resume rejected: inconsistent diagnostics after last accepted sample")
    return start + len(selections)


def _load_production_resume_state(
    *,
    output_dir: str | Path,
    final_path: Path,
    min_path: Path,
    continue_run: bool,
    fault_locations: Sequence[int],
    fault_impedances: Sequence[float],
    expected_integration_contract: Mapping[str, Any],
    expected_sampling_config: Mapping[str, Any],
) -> dict[str, Any]:
    state_paths = _production_state_paths(output_dir)
    managed_paths = [final_path, min_path, *state_paths.values()]
    if not continue_run:
        existing = [str(path) for path in managed_paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Production output files already exist. Use --continue after verifying "
                "the run state, or choose a fresh --output-dir/--probml-basename. "
                f"Existing paths: {existing}"
            )
        return {
            "accepted_count": 0,
            "next_sample_idx": 0,
            "total_candidate_attempts": 0,
            "records": [],
            "scenario_metadata": {},
            "simulation_log": {},
            "progress": {},
            "source_counts": {},
        }

    resume = validate_probml_resume_pair(
        final_path,
        min_path,
        expected_integration_contract=expected_integration_contract,
    )
    progress = _read_json_file(state_paths["progress"], {})
    records = _read_jsonl(state_paths["diagnostics"])
    if progress:
        if progress.get("handoff_correctness_version") != _HANDOFF_CORRECTNESS_VERSION:
            raise ValueError(
                "Resume rejected: handoff correctness version "
                f"{progress.get('handoff_correctness_version')!r} does not match "
                f"{_HANDOFF_CORRECTNESS_VERSION}. The corrected replay PF handoff "
                "requires a fresh output directory. "
                "Existing NPZ files remain readable."
            )
        _assert_integration_contract_matches(
            progress.get("integration_contract"),
            expected_integration_contract,
            source="acopf_init_progress.json",
        )
        progress_accepted = int(progress.get("accepted_count", -1))
        progress_next_sample = int(progress.get("next_sample_idx", -1))
        if progress_accepted != int(resume["accepted_count"]):
            raise ValueError(
                "Resume rejected: progress accepted_count disagrees with final/min NPZ "
                f"({progress_accepted} != {resume['accepted_count']}). Repair the "
                "output directory by restoring a matching progress file or removing "
                "partial outputs before rerunning."
            )
        resume["next_sample_idx"] = _next_sample_after_rejections(resume["next_sample_idx"], records)
        if progress_next_sample != int(resume["next_sample_idx"]):
            raise ValueError(
                "Resume rejected: progress next_sample_idx disagrees with final/min NPZ "
                f"({progress_next_sample} != {resume['next_sample_idx']}). Repair the "
                "output directory by restoring a matching progress file or removing "
                "partial outputs before rerunning."
            )
    elif resume["accepted_count"]:
        raise ValueError(
            "Resume rejected: NPZ rows exist but acopf_init_progress.json is missing. "
            "Restore the matching progress file or start from a clean output directory."
        )

    scenario_metadata = _read_json_file(state_paths["scenario_metadata"], {})
    simulation_log = _read_json_file(state_paths["simulation_log"], {})
    expected_fault_rows = (
        int(resume["accepted_count"]) * len(fault_locations) * len(fault_impedances)
    )
    if len(simulation_log) != expected_fault_rows:
        raise ValueError(
            "Resume rejected: simulation_log.json row count disagrees with NPZ rows "
            f"({len(simulation_log)} != {expected_fault_rows}). Repair the output "
            "directory by restoring matching log/metadata files or removing partial outputs."
        )
    if len(scenario_metadata) != expected_fault_rows:
        raise ValueError(
            "Resume rejected: scenario_metadata.json row count disagrees with NPZ rows "
            f"({len(scenario_metadata)} != {expected_fault_rows}). Repair the output "
            "directory by restoring matching metadata or removing partial outputs."
        )

    saved_sampling = progress.get("sampling_config")
    if saved_sampling is not None:
        if saved_sampling != dict(expected_sampling_config):
            raise ValueError(
                "Resume rejected: sampling settings changed: "
                f"saved={saved_sampling}, requested={dict(expected_sampling_config)}. "
                "Use the original sampling settings or choose a new output directory."
            )
    elif progress or records or resume["accepted_count"]:
        if "acopf_iteration_policy" in expected_sampling_config:
            raise ValueError("Resume rejected: missing ACOPF iteration sampling settings")
        # Older runs logged the source seed but not the sampling flag.
        logged_seeds = {
            int(record["source_seed"])
            for record in records
            if record.get("record_type") == "initialization_source_selection"
            and "source_seed" in record
        }
        if logged_seeds and logged_seeds != {expected_sampling_config["source_seed"]}:
            raise ValueError(
                "Resume rejected: --source-seed disagrees with existing diagnostics "
                f"(saved={sorted(logged_seeds)}, "
                f"requested={expected_sampling_config['source_seed']}). "
                "Use the original seed or choose a new output directory."
            )
        print(
            "Warning: legacy output has no saved sampling_config; the original "
            "--use-source-seed-for-samples setting cannot be verified. "
            f"Continuing with {dict(expected_sampling_config)}. These must match "
            "the original run and will be saved in the next checkpoint.",
            file=sys.stderr,
        )

    return {
        "accepted_count": int(resume["accepted_count"]),
        "next_sample_idx": int(resume["next_sample_idx"]),
        "total_candidate_attempts": int(progress.get("total_candidate_attempts", 0)),
        "records": records,
        "scenario_metadata": dict(scenario_metadata),
        "simulation_log": dict(simulation_log),
        "progress": progress,
        "source_counts": _npz_source_counts(final_path),
        "integration_contract": resume.get("integration_contract", expected_integration_contract),
    }


def _fault_result_entries(
    fault_results: Sequence[Mapping[str, Any]],
    *,
    sample_idx: int,
    operating_point_id: str,
    accepted_operating_point_index: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata: dict[str, Any] = {}
    simulation_log: dict[str, Any] = {}
    for result in fault_results:
        sid = str(result["scenario_id"])
        base = {
            "sample_idx": int(sample_idx),
            "fault_location": int(result["fault_location"]),
            "fault_impedance": float(result["fault_impedance"]),
            "operating_point_id": str(operating_point_id),
            "accepted_operating_point_index": int(accepted_operating_point_index),
            "initialization_source": str(result.get("initialization_source", "acopf")),
            "acopf_feasible": bool(result.get("acopf_feasible", True)),
            "tsi_final": float(result["tsi_final"]),
            "tsi_min": float(result["tsi_min"]),
            "file": None,
            "handoff_report_path": result.get("handoff_report_path"),
            "handoff_summary": result.get("handoff_summary"),
        }
        metadata[sid] = dict(base)
        simulation_log[sid] = {
            **base,
            "scenario_id": sid,
            "accepted": True,
            "reject_reason": None,
            "simulation_diverged": False,
            "history_file": result.get("history_file"),
            "final_simulation_time_s": result.get("final_simulation_time_s"),
        }
        if result.get("power_flow_validation") is not None:
            simulation_log[sid]["power_flow_validation"] = _json_safe(
                result["power_flow_validation"]
            )
        if result.get("dynamic_limit_diagnostics") is not None:
            simulation_log[sid]["dynamic_limit_diagnostics"] = _json_safe(
                result["dynamic_limit_diagnostics"]
            )
    return metadata, simulation_log


def _delete_case_dir(case_dir: Any) -> None:
    if not case_dir:
        return
    path = Path(case_dir)
    if path.exists():
        shutil.rmtree(path)


def _print_production_progress(
    progress: Mapping[str, Any],
    *,
    start_time: float | None = None,
    start_accepted_count: int = 0,
) -> None:
    elapsed = 0.0 if start_time is None else max(0.0, time.time() - float(start_time))
    accepted = int(progress["accepted_count"])
    target = int(progress["target_accepted_scenarios"])
    attempts = int(progress["total_candidate_attempts"])
    accepted_this_run = max(0, accepted - int(start_accepted_count))
    completion = accepted / target if target else 1.0
    acceptance_rate = accepted / attempts if attempts else 0.0
    accepted_per_hour = accepted_this_run / elapsed * 3600.0 if elapsed > 0.0 else 0.0
    if accepted_this_run > 0 and accepted < target:
        eta = elapsed * (target - accepted) / accepted_this_run
    else:
        eta = 0.0
    source_counts = progress.get("initialization_source_counts") or {}
    source_text = ", ".join(
        f"{key}={int(value)}" for key, value in sorted(source_counts.items())
    )
    if not source_text:
        source_text = "none"
    print(
        "ACOPF production | "
        f"accepted OPs {accepted}/{target} ({completion:.1%}) | "
        f"candidate attempts {progress['total_candidate_attempts']}/"
        f"{progress['max_total_attempts']} | "
        f"OP acceptance/attempt {acceptance_rate:.1%} | "
        f"accepted OP rate {accepted_per_hour:.2f}/hr | "
        f"fault rows {progress['fault_rows_completed']} | "
        f"diagnostics {progress['diagnostic_records']} | "
        f"sources {source_text} | "
        f"next sample {progress['next_sample_idx']} | "
        f"last: {progress.get('reject_reason') or 'accepted'} | "
        f"elapsed {timedelta(seconds=int(elapsed))} | "
        f"ETA {timedelta(seconds=int(eta))}"
    )


def run_acopf_production(
    *,
    config_path: str | Path,
    output_dir: str | Path,
    acopf_config: AcopfInitializationConfig,
    acopf_probability: float | None = None,
    source_seed: int | None = None,
    use_source_seed_for_samples: bool = False,
    target_accepted_scenarios: int | None = None,
    max_total_attempts: int | None = None,
    continue_run: bool = False,
    sample_idx_start: int = 0,
    uqgrid_root: str | Path | None = None,
    pf_verbose: bool = False,
    fault_locations: Sequence[int] | str | None = None,
    fault_impedances: Sequence[float] | str | None = None,
    n_jobs: int | None = None,
    parallel_timeout_s: float = 600.0,
    probml_basename: str | None = None,
    keep_intermediate_acopf_cases: bool = False,
    keep_failed_acopf_cases: bool = True,
    keep_fault_histories: bool = False,
    debug_tracebacks: bool = False,
    acopf_context_func: Callable[..., Mapping[str, Any]] = prepare_acopf_candidate_context,
    direct_context_func: Callable[..., Mapping[str, Any]] = prepare_uqgrid_candidate_context,
    state_metadata_func: Callable[..., Mapping[str, Any]] = export_delta_state_metadata,
    fault_runner_func: Callable[..., Sequence[Mapping[str, Any]]] = run_fault_replay_tasks,
    candidate_func: Callable[..., Mapping[str, Any]] | None = None,
    op_config_resolver: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    acopf_runner_func: Callable[..., Mapping[str, Any]] = run_exajugo_acopf,
    pf_validator_func: Callable[..., Mapping[str, Any]] = validate_acopf_power_flow,
) -> dict[str, Any]:
    """Run production ACOPF/direct-UQGrid scenario generation."""
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = Path(config_path).expanduser()
    config = _load_json_config(config_path)
    integration_contract = _integration_contract_from_config(config)
    model_cfg = config["model"]
    scenario_cfg = config.get("scenarios", {}) or {}
    exec_cfg = config.get("execution", {}) or {}

    n_bus = int(model_cfg.get("n_bus", 0))
    if n_bus <= 0:
        raise ValueError("Production mode requires model.n_bus in the config")
    target = int(
        target_accepted_scenarios
        if target_accepted_scenarios is not None
        else scenario_cfg.get("target_accepted_scenarios", 1000)
    )
    if target <= 0:
        raise ValueError("target_accepted_scenarios must be positive")

    if max_total_attempts is None:
        max_total_attempts = scenario_cfg.get("max_total_attempts")
    if max_total_attempts is None:
        max_attempts_per_scenario = int(
            (config.get("operating_point", {}) or {}).get("max_attempts_per_scenario", 100)
        )
        max_total_attempts = target * max_attempts_per_scenario
    max_attempts = int(max_total_attempts)
    if max_attempts <= 0:
        raise ValueError("max_total_attempts must be positive")

    fault_locations_value = (
        fault_locations if fault_locations is not None else scenario_cfg.get("fault_locations", "all")
    )
    fault_locations_list = resolve_fault_locations(fault_locations_value, n_bus=n_bus)
    fault_impedances_list = parse_float_list(
        fault_impedances,
        default=scenario_cfg.get("fault_impedances", [1e-4]),
    )
    if not fault_locations_list or not fault_impedances_list:
        raise ValueError("Production mode requires at least one fault location and impedance")
    task_count = len(fault_locations_list) * len(fault_impedances_list)
    requested_n_jobs = (
        int(n_jobs)
        if n_jobs is not None
        else int(exec_cfg.get("n_jobs", task_count))
    )
    effective_n_jobs = _effective_n_jobs(requested_n_jobs, task_count)
    resolved_acopf_probability = parse_probability(
        acopf_probability
        if acopf_probability is not None
        else getattr(acopf_config, "acopf_probability", 1.0)
    )
    resolved_source_seed = int(
        source_seed if source_seed is not None else getattr(acopf_config, "source_seed", 1234)
    )
    sampling_config = {
        "source_seed": resolved_source_seed,
        "use_source_seed_for_samples": bool(use_source_seed_for_samples),
    }

    if resolved_acopf_probability > 0:
        sampling_config.update(
            acopf_iteration_policy="one_final_per_five_v1",
            slack_redistribution_cap_mw=acopf_config.slack_redistribution_cap_mw,
        )

    basename = probml_basename or _default_probml_basename(config)
    final_path, min_path = _probml_output_paths(output_dir, basename)
    resume_state = _load_production_resume_state(
        output_dir=output_dir,
        final_path=final_path,
        min_path=min_path,
        continue_run=continue_run,
        fault_locations=fault_locations_list,
        fault_impedances=fault_impedances_list,
        expected_integration_contract=integration_contract,
        expected_sampling_config=sampling_config,
    )
    records = list(resume_state["records"])
    scenario_metadata = dict(resume_state["scenario_metadata"])
    simulation_log = dict(resume_state["simulation_log"])
    source_counts = dict(resume_state["source_counts"])
    accepted_count = int(resume_state["accepted_count"])
    accepted_index = accepted_count
    sample_idx = int(
        resume_state["next_sample_idx"] if continue_run else int(sample_idx_start)
    )
    total_candidate_attempts = int(resume_state["total_candidate_attempts"])
    latest_probml_outputs = None
    last_sample_idx = sample_idx - 1 if accepted_count else None
    last_reject_reason = None
    progress_start_time = time.time()
    progress_start_accepted_count = accepted_count

    raw_path = _resolve_model_path(
        model_cfg["raw"],
        config_path=config_path,
        uqgrid_root=uqgrid_root,
    )
    dyr_path = _resolve_model_path(
        model_cfg["dyr"],
        config_path=config_path,
        uqgrid_root=uqgrid_root,
    )

    if accepted_count >= target or total_candidate_attempts >= max_attempts:
        progress = _production_progress(
            target_accepted_scenarios=target,
            accepted_count=accepted_count,
            next_sample_idx=sample_idx,
            last_sample_idx=last_sample_idx,
            total_candidate_attempts=total_candidate_attempts,
            max_total_attempts=max_attempts,
            records_written=len(records),
            fault_rows_completed=len(simulation_log),
            probml_outputs=latest_probml_outputs,
            source_counts=source_counts,
            integration_contract=integration_contract,
            sampling_config=sampling_config,
        )
        _write_production_state(
            output_dir,
            progress=progress,
            records=records,
            scenario_metadata=scenario_metadata,
            simulation_log=simulation_log,
        )
        return progress

    state_info = dict(
        state_metadata_func(
            raw_path=raw_path,
            dyr_path=dyr_path,
            output_path=output_dir / "state_metadata.json",
        )
    )

    while accepted_count < target and total_candidate_attempts < max_attempts:
        remaining_attempts = max_attempts - total_candidate_attempts
        initialization_source = select_initialization_source(
            sample_idx,
            acopf_probability=resolved_acopf_probability,
            source_seed=resolved_source_seed,
        )
        records.append(
            {
                "record_type": "initialization_source_selection",
                "sample_idx": int(sample_idx),
                "accepted_operating_point_index": int(accepted_index),
                "initialization_source": initialization_source,
                "acopf_probability": float(resolved_acopf_probability),
                **sampling_config,
            }
        )
        context_kwargs: dict[str, Any] = {
            "config_path": config_path,
            "output_dir": output_dir,
            "sample_idx": sample_idx,
            "accepted_operating_point_index": accepted_index,
            "target_accepted_scenarios": target,
            "max_total_attempts": max_attempts,
            "remaining_attempts": remaining_attempts,
            "uqgrid_root": uqgrid_root,
            "pf_verbose": pf_verbose,
            "source_seed": resolved_source_seed,
            "use_source_seed_for_samples": use_source_seed_for_samples,
        }
        if candidate_func is not None:
            context_kwargs["candidate_func"] = candidate_func
        if op_config_resolver is not None:
            context_kwargs["op_config_resolver"] = op_config_resolver
        if initialization_source == "acopf":
            context_kwargs.update(
                {
                    "acopf_config": acopf_config,
                    "accepted_acopf_count": source_counts.get("acopf", 0),
                    "case_root": "acopf_cases",
                    "acopf_runner_func": acopf_runner_func,
                    "pf_validator_func": pf_validator_func,
                }
            )
            context = dict(acopf_context_func(**context_kwargs))
        else:
            context = dict(direct_context_func(**context_kwargs))
        context.setdefault("initialization_source", initialization_source)
        context.setdefault(
            "acopf_feasible",
            bool(initialization_source == "acopf" and context.get("accepted")),
        )
        context_source = str(context["initialization_source"])
        context_acopf_feasible = bool(context["acopf_feasible"])
        handoff = {key: context.get(key) for key in ("handoff_report_path", "handoff_summary")}
        last_sample_idx = int(context.get("sample_idx", sample_idx))
        candidate_attempts = int(context.get("candidate_attempts", 1))
        total_candidate_attempts += candidate_attempts
        context_records = list(context.get("records", []))
        for record in context_records:
            record.setdefault("initialization_source", context_source)
            record.setdefault("acopf_feasible", context_acopf_feasible)
            if record.get("record_type") == "operating_point_group":
                record.update(handoff)
                record.setdefault("total_candidate_attempts", total_candidate_attempts)
                record.setdefault("faults_required", task_count)
        records.extend(context_records)

        if not context.get("accepted"):
            last_reject_reason = str(context.get("reject_reason", "candidate_rejected"))
            if context.get("case_dir") and not keep_failed_acopf_cases:
                _delete_case_dir(context.get("case_dir"))
            sample_idx += 1
            progress = _production_progress(
                target_accepted_scenarios=target,
                accepted_count=accepted_count,
                next_sample_idx=sample_idx,
                last_sample_idx=last_sample_idx,
                total_candidate_attempts=total_candidate_attempts,
                max_total_attempts=max_attempts,
                records_written=len(records),
                fault_rows_completed=len(simulation_log),
                probml_outputs=latest_probml_outputs,
                reject_reason=last_reject_reason,
                source_counts=source_counts,
                integration_contract=integration_contract,
                sampling_config=sampling_config,
            )
            _write_production_state(
                output_dir,
                progress=progress,
                records=records,
                scenario_metadata=scenario_metadata,
                simulation_log=simulation_log,
            )
            _print_production_progress(
                progress,
                start_time=progress_start_time,
                start_accepted_count=progress_start_accepted_count,
            )
            continue

        tasks = build_fault_replay_tasks(
            sample_idx=int(context["sample_idx"]),
            operating_point_id=str(context["operating_point_id"]),
            accepted_operating_point_index=int(context["accepted_operating_point_index"]),
            fault_locations=fault_locations_list,
            fault_impedances=fault_impedances_list,
        )
        replay_context = {
            "raw_path": str(context["raw_path"]),
            "dyr_path": str(context["dyr_path"]),
            "integration_config": _integration_config_from_config(config),
            "delta_state_indices": list(state_info["delta_state_indices"]),
            "keep_fault_histories": bool(keep_fault_histories),
            "history_dir": str(output_dir / "fault_histories"),
            "debug_tracebacks": bool(debug_tracebacks),
            "initialization_source": context_source,
            "acopf_feasible": context_acopf_feasible,
        }
        if context_source == "acopf":
            replay_context.update(
                {
                    "basecase_path": str(context["basecase_path"]),
                    "case_raw_path": str(context["case_raw_path"]),
                }
            )
            replay_worker_func = replay_acopf_fault_task
        else:
            replay_context["operating_point"] = context["operating_point"]
            replay_worker_func = replay_uqgrid_fault_task
        try:
            if fault_runner_func is run_fault_replay_tasks:
                fault_results = list(
                    fault_runner_func(
                        tasks,
                        replay_context,
                        n_jobs=effective_n_jobs,
                        parallel_timeout_s=float(parallel_timeout_s),
                        worker_func=replay_worker_func,
                    )
                )
            else:
                fault_results = list(
                    fault_runner_func(
                        tasks,
                        replay_context,
                        n_jobs=effective_n_jobs,
                        parallel_timeout_s=float(parallel_timeout_s),
                    )
                )
        except Exception as exc:
            fault_results = []
            records.append(
                {
                    "record_type": "fault_scenario_group",
                    **handoff,
                    "sample_idx": int(context["sample_idx"]),
                    "operating_point_id": str(context["operating_point_id"]),
                    "accepted_operating_point_index": int(
                        context["accepted_operating_point_index"]
                    ),
                    "initialization_source": context_source,
                    "acopf_feasible": context_acopf_feasible,
                    "accepted": False,
                    "reject_reason": "dynamic_fault_failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

        for result in fault_results:
            result.setdefault("initialization_source", context_source)
            result.setdefault("acopf_feasible", context_acopf_feasible)
            result.update(handoff)

        records.extend(fault_results)
        failed, failure_counts, group_reject_reason = _fault_group_failure_summary(
            fault_results,
            expected_count=task_count,
        )
        if len(fault_results) != task_count or failed:
            last_reject_reason = group_reject_reason
            records.append(
                {
                    "record_type": "operating_point_group",
                    "sample_idx": int(context["sample_idx"]),
                    "operating_point_id": str(context["operating_point_id"]),
                    "accepted_operating_point_index": int(
                        context["accepted_operating_point_index"]
                    ),
                    "initialization_source": context_source,
                    "acopf_feasible": context_acopf_feasible,
                    "accepted": False,
                    "reject_reason": group_reject_reason,
                    **handoff,
                    "total_candidate_attempts": total_candidate_attempts,
                    "max_total_attempts": max_attempts,
                    "faults_required": task_count,
                    "faults_successful": sum(
                        1 for result in fault_results if result.get("accepted")
                    ),
                    "fault_failure_reasons": failure_counts,
                }
            )
            if not keep_failed_acopf_cases and context_source == "acopf":
                _delete_case_dir(context.get("case_dir"))
            sample_idx += 1
            progress = _production_progress(
                target_accepted_scenarios=target,
                accepted_count=accepted_count,
                next_sample_idx=sample_idx,
                last_sample_idx=last_sample_idx,
                total_candidate_attempts=total_candidate_attempts,
                max_total_attempts=max_attempts,
                records_written=len(records),
                fault_rows_completed=len(simulation_log),
                probml_outputs=latest_probml_outputs,
                reject_reason=last_reject_reason,
                source_counts=source_counts,
                integration_contract=integration_contract,
                sampling_config=sampling_config,
            )
            _write_production_state(
                output_dir,
                progress=progress,
                records=records,
                scenario_metadata=scenario_metadata,
                simulation_log=simulation_log,
            )
            _print_production_progress(
                progress,
                start_time=progress_start_time,
                start_accepted_count=progress_start_accepted_count,
            )
            continue

        if context_source == "acopf":
            probml_outputs = append_acopf_probml_outputs(
                output_dir=output_dir,
                probml_basename=basename,
                parsed_basecase=context["parsed_basecase"],
                base_mva=float(context["base_mva"]),
                sample_idx=int(context["sample_idx"]),
                fault_locations=fault_locations_list,
                fault_impedances=fault_impedances_list,
                fault_results=fault_results,
                integration_contract=integration_contract,
            )
        else:
            probml_outputs = append_uqgrid_probml_outputs(
                output_dir=output_dir,
                probml_basename=basename,
                operating_point=context["operating_point"],
                sample_idx=int(context["sample_idx"]),
                fault_locations=fault_locations_list,
                fault_impedances=fault_impedances_list,
                fault_results=fault_results,
                integration_contract=integration_contract,
            )
        final_tsi_values = np.asarray(
            [result["tsi_final"] for result in fault_results],
            dtype=float,
        )
        min_tsi_values = np.asarray(
            [result["tsi_min"] for result in fault_results],
            dtype=float,
        )
        records.append(
            {
                "record_type": "operating_point_group",
                "sample_idx": int(context["sample_idx"]),
                "operating_point_id": str(context["operating_point_id"]),
                "accepted_operating_point_index": int(
                    context["accepted_operating_point_index"]
                ),
                "initialization_source": context_source,
                "acopf_feasible": context_acopf_feasible,
                "accepted": True,
                "reject_reason": None,
                "total_candidate_attempts": total_candidate_attempts,
                "max_total_attempts": max_attempts,
                "faults_required": task_count,
                "faults_successful": task_count,
                "effective_n_jobs": effective_n_jobs,
                "final_tsi_min": float(np.nanmin(final_tsi_values)),
                "final_tsi_num_unstable": int(np.sum(final_tsi_values <= 0.0)),
                "min_tsi_min": float(np.nanmin(min_tsi_values)),
                "min_tsi_num_unstable": int(np.sum(min_tsi_values <= 0.0)),
                "probml_outputs": probml_outputs,
                **handoff,
            }
        )
        new_metadata, new_log = _fault_result_entries(
            fault_results,
            sample_idx=int(context["sample_idx"]),
            operating_point_id=str(context["operating_point_id"]),
            accepted_operating_point_index=int(context["accepted_operating_point_index"]),
        )
        scenario_metadata.update(new_metadata)
        simulation_log.update(new_log)
        last_reject_reason = None
        next_accepted_count = accepted_count + 1
        next_sample_idx = sample_idx + 1
        latest_probml_outputs = probml_outputs
        source_counts[context_source] = source_counts.get(context_source, 0) + 1
        progress = _production_progress(
            target_accepted_scenarios=target,
            accepted_count=next_accepted_count,
            next_sample_idx=next_sample_idx,
            last_sample_idx=last_sample_idx,
            total_candidate_attempts=total_candidate_attempts,
            max_total_attempts=max_attempts,
            records_written=len(records),
            fault_rows_completed=len(simulation_log),
            probml_outputs=latest_probml_outputs,
            source_counts=source_counts,
            integration_contract=integration_contract,
            sampling_config=sampling_config,
        )
        _write_production_state(
            output_dir,
            progress=progress,
            records=records,
            scenario_metadata=scenario_metadata,
            simulation_log=simulation_log,
        )
        accepted_count = next_accepted_count
        accepted_index += 1
        sample_idx = next_sample_idx
        if context_source == "acopf" and not keep_intermediate_acopf_cases:
            _delete_case_dir(context.get("case_dir"))
        _print_production_progress(
            progress,
            start_time=progress_start_time,
            start_accepted_count=progress_start_accepted_count,
        )
        gc.collect()

    final_progress = _production_progress(
        target_accepted_scenarios=target,
        accepted_count=accepted_count,
        next_sample_idx=sample_idx,
        last_sample_idx=last_sample_idx,
        total_candidate_attempts=total_candidate_attempts,
        max_total_attempts=max_attempts,
        records_written=len(records),
        fault_rows_completed=len(simulation_log),
        probml_outputs=latest_probml_outputs,
        reject_reason=last_reject_reason,
        source_counts=source_counts,
        integration_contract=integration_contract,
        sampling_config=sampling_config,
    )
    _write_production_state(
        output_dir,
        progress=final_progress,
        records=records,
        scenario_metadata=scenario_metadata,
        simulation_log=simulation_log,
    )
    return final_progress


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ACOPF/UQGrid-initialized scenario generation",
    )
    parser.add_argument("config", nargs="?", help="Scenario generator JSON config")
    parser.add_argument(
        "--smoke-acopf",
        action="store_true",
        help="Run ACOPF handoff smoke integration only",
    )
    parser.add_argument(
        "--smoke-replay",
        action="store_true",
        help="Run ACOPF plus a small dynamic replay smoke integration",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Read production output status without running generation",
    )
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--julia", default=None, help="Julia executable")
    parser.add_argument("--exajugo-root", default=None, help="ExaJuGO repository root")
    parser.add_argument("--exajugo-base-raw", default=None, help="Base ExaJuGO RAW file")
    parser.add_argument("--exajugo-base-rop", default=None, help="Base ExaJuGO ROP file")
    parser.add_argument(
        "--acopf-timeout-s",
        type=float,
        default=None,
        help="ExaJuGO ACOPF subprocess timeout in seconds",
    )
    parser.add_argument(
        "--slack-redistribution-cap-mw",
        type=float,
        default=None,
        help="Maximum total non-slack Pg increase per ACOPF row in MW, including losses (default 3)",
    )
    parser.add_argument(
        "--acopf-probability",
        type=float,
        default=None,
        help="Probability that a production operating point uses ACOPF initialization",
    )
    parser.add_argument(
        "--source-seed",
        type=int,
        default=None,
        help="Seed for deterministic production ACOPF/UQGrid source selection",
    )
    parser.add_argument(
        "--use-source-seed-for-samples",
        action="store_true",
        help="Use source_seed as global_seed for sample generation (diverse samples per folder)",
    )
    parser.add_argument(
        "--target-accepted-scenarios",
        type=int,
        default=None,
        help="Accepted operating-point target; smoke modes default to 1",
    )
    parser.add_argument(
        "--max-total-attempts",
        type=int,
        default=None,
        help="Maximum top-level PF-screened candidate attempts in production mode",
    )
    parser.add_argument(
        "--continue",
        dest="continue_run",
        action="store_true",
        help="Resume a production output directory after validation",
    )
    parser.add_argument("--sample-idx-start", type=int, default=0)
    parser.add_argument("--uqgrid-root", default=None, help="Root for relative model paths")
    parser.add_argument("--pf-verbose", action="store_true", help="Verbose UQGrid PF check")
    parser.add_argument(
        "--fault-locations",
        default=None,
        help="all or comma-separated zero-based UQGrid fault bus indices",
    )
    parser.add_argument(
        "--fault-impedances",
        default=None,
        help="Comma-separated fault impedances",
    )
    parser.add_argument("--n-jobs", type=int, default=None, help="Parallel fault jobs")
    parser.add_argument(
        "--parallel-timeout-s",
        type=float,
        default=600.0,
        help="Timeout for parallel fault replay tasks",
    )
    parser.add_argument("--probml-basename", default=None, help="ProbML output basename")
    parser.add_argument(
        "--keep-intermediate-acopf-cases",
        action="store_true",
        help="Keep accepted ACOPF case directories after successful row writes",
    )
    parser.add_argument(
        "--keep-failed-acopf-cases",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep failed ACOPF case directories for debugging",
    )
    parser.add_argument(
        "--keep-fault-histories",
        action="store_true",
        help="Write dense per-fault histories for debugging",
    )
    parser.add_argument(
        "--debug-tracebacks",
        action="store_true",
        help="Print dynamic replay tracebacks from workers",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if args.smoke_acopf and args.smoke_replay:
        parser.error("Use only one of --smoke-acopf or --smoke-replay")
    if not args.output_dir:
        parser.error("--output-dir is required")

    if args.status:
        config = _load_json_config(args.config) if args.config else None
        status = read_acopf_production_status(
            output_dir=args.output_dir,
            probml_basename=args.probml_basename,
            config=config,
        )
        print(json.dumps(_json_safe(status), sort_keys=True))
        return 0

    if args.continue_run and (args.smoke_acopf or args.smoke_replay):
        parser.error("--continue is only supported in production mode")
    if not args.config:
        parser.error("generation modes require a config file")

    try:
        config = _load_json_config(args.config)
    except Exception as exc:
        _emit_preflight_report(
            [
                _preflight_fail(
                    "Config JSON",
                    f"could not load {args.config}: {type(exc).__name__}: {exc}",
                    "Provide a readable JSON scenario config file.",
                )
            ]
        )
        return 2

    source_section = config.get("acopf_initialization", {}) or {}
    source_probability = parse_probability(
        _get_optional_attr(args, "acopf_probability")
        if _get_optional_attr(args, "acopf_probability") is not None
        else source_section.get("acopf_probability", 1.0)
    )
    require_acopf_paths = bool(args.smoke_acopf or args.smoke_replay or source_probability > 0.0)
    acopf_config = resolve_acopf_initialization_config(
        args,
        config,
        require_paths=False,
    )
    preflight_checks = collect_startup_preflight_checks(
        config_path=args.config,
        config=config,
        args=args,
        acopf_config=acopf_config,
        require_acopf_paths=require_acopf_paths,
        dynamic_replay=bool(args.smoke_replay or not args.smoke_acopf),
    )
    _emit_preflight_report(preflight_checks)
    if _preflight_failures(preflight_checks):
        return 2

    if args.smoke_replay:
        progress = run_acopf_replay_smoke(
            config_path=args.config,
            output_dir=args.output_dir,
            acopf_config=acopf_config,
            target_accepted_scenarios=args.target_accepted_scenarios or 1,
            sample_idx_start=args.sample_idx_start,
            uqgrid_root=args.uqgrid_root,
            pf_verbose=args.pf_verbose,
            use_source_seed_for_samples=args.use_source_seed_for_samples,
            fault_locations=args.fault_locations,
            fault_impedances=args.fault_impedances,
            n_jobs=args.n_jobs,
            parallel_timeout_s=args.parallel_timeout_s,
            probml_basename=args.probml_basename,
            keep_fault_histories=args.keep_fault_histories,
            debug_tracebacks=args.debug_tracebacks,
        )
    elif args.smoke_acopf:
        progress = run_acopf_smoke(
            config_path=args.config,
            output_dir=args.output_dir,
            acopf_config=acopf_config,
            target_accepted_scenarios=args.target_accepted_scenarios or 1,
            sample_idx_start=args.sample_idx_start,
            uqgrid_root=args.uqgrid_root,
            pf_verbose=args.pf_verbose,
            use_source_seed_for_samples=args.use_source_seed_for_samples,
        )
    else:
        progress = run_acopf_production(
            config_path=args.config,
            output_dir=args.output_dir,
            acopf_config=acopf_config,
            acopf_probability=args.acopf_probability,
            source_seed=args.source_seed,
            use_source_seed_for_samples=args.use_source_seed_for_samples,
            target_accepted_scenarios=args.target_accepted_scenarios,
            max_total_attempts=args.max_total_attempts,
            continue_run=args.continue_run,
            sample_idx_start=args.sample_idx_start,
            uqgrid_root=args.uqgrid_root,
            pf_verbose=args.pf_verbose,
            fault_locations=args.fault_locations,
            fault_impedances=args.fault_impedances,
            n_jobs=args.n_jobs,
            parallel_timeout_s=args.parallel_timeout_s,
            probml_basename=args.probml_basename,
            keep_intermediate_acopf_cases=args.keep_intermediate_acopf_cases,
            keep_failed_acopf_cases=args.keep_failed_acopf_cases,
            keep_fault_histories=args.keep_fault_histories,
            debug_tracebacks=args.debug_tracebacks,
        )
    print(json.dumps(_json_safe(progress), sort_keys=True))
    if progress.get("stage") == "stage_4_production":
        return 0 if progress.get("completed") else 1
    return 0 if progress.get("accepted") else 1


if __name__ == "__main__":
    raise SystemExit(main())
