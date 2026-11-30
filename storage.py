"""Persistence of raw traces and compact BO history."""

import csv
import dataclasses
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import ExperimentConfig
from measurement import Measurement

# One persistent table across all runs and all days -- deliberately outside
# any single day's data_mother_path folder, so it keeps accumulating rows
# regardless of which day/device/sweep is currently running.
RUN_LOG_PATH = Path(r"D:\Ferroelectric_BTO_optimization\run_log.csv")
RUN_LOG_COLUMNS = ["logged_at", "run_timestamp", "device_name", "mode",
                   "rise_basis", "rise_points", "initial_random_measurements", "bo_steps",
                   "p_lower_relative_tolerance", "reference_interval", "sweep_label", "repeat_index",
                   "sweep_overrides_json", "output_directory"]
# bo_history columns after the V/Measured_V ones, taken from the optimizer's
# result row ("candidate" is written as an integer, blank outside confirmation).
_HISTORY_COLUMNS = ("Work", "Work_NORM", "delta_P", "delta_P_NORM",
                    "P_target", "P_lower_bound", "P_violation", "P_lower", "P_lower_NORM",
                    "P_SCALE", "WORK_SCALE", "feasible", "phase", "phase_evaluation", "candidate")
# "total_work" mode: Work = integral(V * I_P dt) over the P rise; U_charge =
# integral(I_U dt) / area over U's rise + flat top (the constraint), U_target
# its linear-rise reference, U_limit = U_target * (1 + u_charge_relative_tolerance);
# P_rise_charge = integral(I_P dt) / area over the P rise (capacitive and
# leakage charge included -- not the switched polarization alone).
_TOTAL_WORK_HISTORY_COLUMNS = ("Work", "Work_NORM", "U_charge", "U_charge_NORM", "U_target", "U_limit",
                               "P_rise_charge", "U_SCALE", "WORK_SCALE",
                               "feasible", "phase", "phase_evaluation", "candidate")
# Value given to a column for runs logged before that column existed.
_RUN_LOG_LEGACY_DEFAULTS = {"rise_basis": "points", "reference_interval": 0}


def _upgrade_run_log() -> list[str]:
    """Rewrite an older run log so it has every current column; return its header."""
    with RUN_LOG_PATH.open(newline="") as handle:
        reader = csv.DictReader(handle)
        old_columns = reader.fieldnames or []
        rows = list(reader)
    columns = RUN_LOG_COLUMNS + [name for name in old_columns if name not in RUN_LOG_COLUMNS]
    if old_columns == columns:
        return columns
    for row in rows:
        for name in columns:
            if name not in old_columns:
                row[name] = _RUN_LOG_LEGACY_DEFAULTS.get(name, "")
    with RUN_LOG_PATH.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return columns


def append_run_log(cfg: ExperimentConfig, sweep_label: str = "",
                    sweep_overrides: dict | None = None, repeat_index: int | None = None) -> None:
    """Append one row recording when this run started and which parameters it
    used. Called once per run (single runs and every run of a sweep alike),
    so D:\\Ferroelectric_BTO_optimization\\run_log.csv accumulates a complete
    history of every experiment ever launched."""
    RUN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    columns = _upgrade_run_log() if RUN_LOG_PATH.exists() else None
    row = {
        "logged_at": dt.datetime.now().isoformat(timespec="seconds"),
        "run_timestamp": cfg.run_timestamp,
        "device_name": cfg.device.device_name,
        "mode": cfg.bo.mode,
        "rise_basis": cfg.waveform.rise_basis,
        "rise_points": cfg.bo.rise_points,
        "initial_random_measurements": cfg.bo.initial_random_measurements,
        "bo_steps": cfg.bo.bo_steps,
        "p_lower_relative_tolerance": cfg.bo.p_lower_relative_tolerance,
        "reference_interval": cfg.bo.reference_interval,
        "sweep_label": sweep_label,
        "repeat_index": repeat_index if repeat_index is not None else "",
        "sweep_overrides_json": json.dumps(sweep_overrides or {}),
        "output_directory": str(cfg.output_directory),
    }
    with RUN_LOG_PATH.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or RUN_LOG_COLUMNS, restval="")
        if columns is None:
            writer.writeheader()
        writer.writerow(row)


def save_run_config(cfg: ExperimentConfig) -> None:
    """Write every scan parameter (instrument, waveform, BO, device settings) to a log file."""
    cfg.output_directory.mkdir(parents=True, exist_ok=True)
    config_path = cfg.output_directory / f"run_config_{cfg.run_timestamp}.json"
    payload = dataclasses.asdict(cfg)
    payload["output_directory"] = str(cfg.output_directory)
    payload["history_file"] = str(cfg.history_file)
    with config_path.open("w") as handle:
        json.dump(payload, handle, indent=2, default=str)


def save_measurement(measurement: Measurement, iteration: int, result: dict, cfg: ExperimentConfig) -> None:
    trace_path, rise_path = _write_traces(measurement, cfg.output_directory,
                                          f"{cfg.run_timestamp}_iteration_{iteration:03d}")
    new_file = not cfg.history_file.exists()
    columns = _TOTAL_WORK_HISTORY_COLUMNS if cfg.bo.mode == "total_work" else _HISTORY_COLUMNS
    with cfg.history_file.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["evaluation", "trace_file", "rise_file",
                             # V0..Vn is what BO proposed/commanded -- this is
                             # what Xopt's GP is fit against. Measured_V0..Vn
                             # is what the scope actually measured at those
                             # same knot times; the two can differ (AWG DAC
                             # quantization, slew-rate limiting, cabling, ...).
                             *[f"V{i}" for i in range(measurement.proposed_control_voltages_v.size)],
                             *[f"Measured_V{i}" for i in range(measurement.measured_control_voltages_v.size)],
                             # candidate: confirmation phase only, which top protocol (1 = BO's best).
                             *columns])
        writer.writerow([iteration, trace_path.name, rise_path.name,
                         *measurement.proposed_control_voltages_v,
                         *measurement.measured_control_voltages_v,
                         *[result[name] for name in columns[:-1]],
                         "" if pd.isna(result.get("candidate")) else int(result["candidate"])])


def _write_traces(measurement: Measurement, folder: Path, stem: str, prefix: str = "") -> tuple[Path, Path]:
    """Full scope trace and PUND-subtracted rise window as
    <prefix>trace_<stem>.csv and <prefix>rise_<stem>.csv in folder."""
    folder.mkdir(parents=True, exist_ok=True)
    trace_path = folder / f"{prefix}trace_{stem}.csv"
    with trace_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        # voltage_v is whichever the run used for analysis (raw or
        # sense-resistor-corrected); voltage_measured_v/voltage_resistor_v
        # are always the raw measured voltage and I*R_sense, so the
        # correction (if any) stays reconstructable from the CSV alone.
        writer.writerow(["time_s", "current_a", "voltage_v", "voltage_measured_v", "voltage_resistor_v"])
        writer.writerows(zip(measurement.time_s, measurement.current_a, measurement.voltage_v,
                             measurement.voltage_measured_v, measurement.voltage_resistor_v))
    rise_path = folder / f"{prefix}rise_{stem}.csv"
    with rise_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        # rise_current_a: I_P, nothing subtracted; rise_current_diff_a: I_P - I_U
        # (a true PUND subtraction in "total_work" mode only for the linear rise).
        writer.writerow(["rise_time_s", "rise_voltage_v", "rise_voltage_measured_v",
                         "rise_voltage_resistor_v", "rise_current_diff_a", "rise_current_a"])
        writer.writerows(zip(measurement.rise_time_s, measurement.rise_voltage_v,
                             measurement.rise_voltage_measured_v, measurement.rise_voltage_resistor_v,
                             measurement.rise_current_diff_a, measurement.rise_current_a))
    return trace_path, rise_path


def save_warmup_measurement(measurement: Measurement, index: int, cfg: ExperimentConfig) -> None:
    """One linear warm-up pulse: its trace/rise CSVs and a row of
    warmup_<timestamp>.csv (Work, delta_P, measured knots; "total_work" mode
    also U_charge and P_rise_charge), all in the run folder's warmup/
    subfolder. Not part of the BO history."""
    folder = cfg.output_directory / "warmup"
    trace_path, rise_path = _write_traces(measurement, folder, f"{cfg.run_timestamp}_{index:03d}",
                                          prefix="warmup_")
    table_path = folder / f"warmup_{cfg.run_timestamp}.csv"
    new_file = not table_path.exists()
    knots = measurement.measured_control_voltages_v
    total_work = cfg.bo.mode == "total_work"
    with table_path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["warmup", "logged_at", "trace_file", "rise_file",
                             *[f"V{i}" for i in range(measurement.proposed_control_voltages_v.size)],
                             *[f"Measured_V{i}" for i in range(knots.size)], "Work", "delta_P",
                             *(["U_charge", "P_rise_charge"] if total_work else [])])
        writer.writerow([index, dt.datetime.now().isoformat(timespec="seconds"),
                         trace_path.name, rise_path.name,
                         *measurement.proposed_control_voltages_v, *knots,
                         measurement.work_j, measurement.delta_p_c_per_m2,
                         *([measurement.u_charge_c_per_m2, measurement.p_rise_charge_c_per_m2]
                           if total_work else [])])


def save_confirmation_summary(cfg: ExperimentConfig, summary) -> Path:
    path = cfg.output_directory / f"confirm_summary_{cfg.run_timestamp}.csv"
    summary.to_csv(path, index=False)
    return path


# History columns that depend on the linear-rise reference, not just on the row's own measurement.
_REFERENCED_COLUMNS = ("Work_NORM", "delta_P_NORM", "P_target", "P_lower_bound", "P_violation",
                       "P_lower_NORM", "P_SCALE", "WORK_SCALE", "feasible")
_TOTAL_WORK_REFERENCED_COLUMNS = ("Work_NORM", "U_charge_NORM", "U_target", "U_limit",
                                  "U_SCALE", "WORK_SCALE", "feasible")


def rewrite_history_references(cfg: ExperimentConfig, data) -> None:
    """A new linear rise moves the reference of rows already written to the
    history CSV (see BayesianRiseOptimizer._fit_reference); overwrite their
    referenced columns with the optimizer's current values. Written to a
    temporary file first, so an interrupted rewrite never loses the history."""
    with cfg.history_file.open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        rows = list(reader)
    referenced = _TOTAL_WORK_REFERENCED_COLUMNS if cfg.bo.mode == "total_work" else _REFERENCED_COLUMNS
    for row in rows:
        current = data.loc[int(row["evaluation"])]
        for name in referenced:
            row[name] = current[name]
    temporary = cfg.history_file.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(cfg.history_file)
