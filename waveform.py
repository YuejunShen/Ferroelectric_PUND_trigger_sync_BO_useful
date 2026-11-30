"""Pure functions for constructing the physical PUND ARB waveform.

Pulse train: pre-baseline -> reset pulse (negative, linear ramps) -> gap1 ->
positive pulse 1 (BO-shaped rise -> flat top -> linear fall) -> gap2 ->
positive pulse 2 (identical BO-shaped rise -> flat top -> linear fall) ->
post-baseline. Only the rise of the two positive pulses is arbitrary; both
positive pulses share the exact same rise shape, which is required for PUND
leakage cancellation (subtracting pulse 2 from pulse 1 only isolates the
switching current if both pulses were driven with an identical stimulus).

The flat top's amplitude is fixed at cfg.positive_amplitude_v (the reset
pulse is its negative, both from cfg.amplitude_v) -- independent of wherever
the arbitrary rise ends up: the rise is
concatenated directly into the flat top with no forced continuity, so BO is
free to shape the approach without that shape also having to hit the target
amplitude at its last knot.

BOConfig.mode == "total_work" (build_pund_waveform(..., total_work=True))
uses a different pair: positive pulse 1 (P) is the BO-shaped rise followed
directly by a linear fall to 0 from the rise's last value (no flat top);
positive pulse 2 (U) is always the linear reference rise -> flat top ->
linear fall. U is then the same for every protocol, so any extra charge it
draws over the linear reference is polarization P left unswitched.
"""

from dataclasses import dataclass
import math

import numpy as np

from config import PUNDWaveformConfig


@dataclass(frozen=True)
class ArbWaveform:
    voltage_v: np.ndarray
    sample_rate_hz: float

    @property
    def duration_s(self) -> float:
        return self.voltage_v.size / self.sample_rate_hz


@dataclass(frozen=True)
class PundTiming:
    """Offsets (seconds, relative to the AWG buffer restart / t=0) needed to
    locate each positive pulse's rise window in a captured trace."""
    pulse_width_s: float
    rise_time_s: float
    first_rise_start_s: float
    second_rise_start_s: float
    period_duration_s: float


def _constant(value: float, duration_s: float, sample_rate_hz: float) -> np.ndarray:
    if duration_s < 0:
        raise ValueError("Durations cannot be negative")
    count = int(round(duration_s * sample_rate_hz))
    return np.full(max(0, count), value, dtype=float)


def _ramp(start: float, stop: float, duration_s: float, sample_rate_hz: float) -> np.ndarray:
    if duration_s < 0:
        raise ValueError("Durations cannot be negative")
    count = int(round(duration_s * sample_rate_hz))
    if count <= 0:
        return np.empty(0, dtype=float)
    return np.linspace(start, stop, count, endpoint=False, dtype=float)


def rise_voltage(controls: np.ndarray, normalized_t: np.ndarray, basis: str) -> np.ndarray:
    """Evaluate the rise V at normalized times in [0, 1] from BO controls.

    "points": controls are voltages at evenly spaced times, linearly
    interpolated. "bernstein": controls are Bernstein coefficients c_k, so
    V(s) = sum_k c_k * C(n, k) * s^k * (1 - s)^(n - k) with n = len(c) - 1.
    """
    controls = np.asarray(controls, dtype=float)
    s = np.clip(np.asarray(normalized_t, dtype=float), 0.0, 1.0)
    if basis == "points":
        return np.interp(s, np.linspace(0.0, 1.0, controls.size), controls)
    if basis == "bernstein":
        degree = controls.size - 1
        k = np.arange(degree + 1)
        binomial = np.array([math.comb(degree, i) for i in k], dtype=float)
        terms = binomial * s[..., None] ** k * (1.0 - s[..., None]) ** (degree - k)
        return terms @ controls
    raise ValueError(f"Unknown rise basis {basis!r}")


def build_shaped_rise(control_voltages_v: np.ndarray, rise_time_s: float, sample_rate_hz: float,
                      basis: str = "points") -> np.ndarray:
    """Evaluate the BO controls (knots or Bernstein coefficients, see
    rise_voltage) on the rise's sample grid. The last control is just the
    rise's own endpoint -- it does not set the pulse's flat-top voltage (see
    build_pund_waveform), so no continuity with the following constant
    segment is implied or required."""
    controls = np.asarray(control_voltages_v, dtype=float)
    if controls.ndim != 1 or controls.size < 2:
        raise ValueError("control_voltages_v must be a 1D array with at least 2 points")
    if not np.all(np.isfinite(controls)):
        raise ValueError("Voltage points must be finite")
    count = int(round(rise_time_s * sample_rate_hz))
    if count <= 0:
        raise ValueError("rise_time_s must be positive")
    return rise_voltage(controls, np.linspace(0.0, 1.0, count), basis)


def positive_rise_windows(cfg: PUNDWaveformConfig, total_work: bool = False) -> PundTiming:
    """Offsets of each positive pulse's rise onset, relative to the AWG
    buffer restart (t=0 = start of pre_baseline_s). total_work: the
    "total_work" mode's pulses (P has no flat top, see the module docstring)."""
    reset_pulse_duration = cfg.reset_width_s + 2.0 * cfg.other_ramp_s
    positive_pulse_duration = cfg.rise_time_s + cfg.pulse_width_s + cfg.other_ramp_s
    first_pulse_duration = (cfg.rise_time_s + cfg.other_ramp_s) if total_work else positive_pulse_duration
    first_rise_start = cfg.pre_baseline_s + reset_pulse_duration + cfg.gap1_s
    second_rise_start = first_rise_start + first_pulse_duration + cfg.gap2_s
    period_duration = (second_rise_start + positive_pulse_duration
                       + cfg.post_baseline_s)
    return PundTiming(
        pulse_width_s=cfg.pulse_width_s,
        rise_time_s=cfg.rise_time_s,
        first_rise_start_s=first_rise_start,
        second_rise_start_s=second_rise_start,
        period_duration_s=period_duration,
    )


def build_pund_waveform(control_voltages_v: np.ndarray, cfg: PUNDWaveformConfig,
                        total_work: bool = False) -> tuple[ArbWaveform, PundTiming]:
    """total_work: build the "total_work" mode's P and U (see the module docstring)."""
    # Point count is whatever control_voltages_v provides -- how many knots
    # to use is a BO search-space decision (BOConfig.rise_points), not a
    # waveform-building one; build_shaped_rise below only requires >= 2.
    controls = np.asarray(control_voltages_v, dtype=float)
    allowed_minimum = min(cfg.linear_minimum_voltage_v, cfg.minimum_voltage_v)
    allowed_maximum = max(cfg.linear_maximum_voltage_v, cfg.maximum_voltage_v)
    if np.any((controls < allowed_minimum) | (controls > allowed_maximum)):
        raise ValueError("A rise voltage point is outside the configured linear/BO ranges")
    if np.any(np.abs(controls) > cfg.safety_max_voltage_v):
        raise ValueError("A rise voltage point exceeds safety_max_voltage_v")
    # Segments are built from rounded sample counts but the analysis windows
    # (positive_rise_windows) use the nominal times, so a fractional sample
    # misaligns the U window against the U pulse -- refuse it.
    durations = {"rise_time_s": cfg.rise_time_s, "pulse_width_s": cfg.pulse_width_s,
                 "reset_width_s": cfg.reset_width_s,
                 "other_ramp_s": cfg.other_ramp_s, "pre_baseline_s": cfg.pre_baseline_s,
                 "post_baseline_s": cfg.post_baseline_s, "gap1_s": cfg.gap1_s, "gap2_s": cfg.gap2_s}
    fractional = {name: value for name, value in durations.items()
                  if abs(value * cfg.sample_rate_hz - round(value * cfg.sample_rate_hz)) > 1e-6}
    if fractional:
        raise ValueError(f"Not a whole number of samples at {cfg.sample_rate_hz:g} Sa/s: {fractional} "
                         "-- round them (multiples of 10 ns at 100 MSa/s)")

    # Flat-top amplitude is fixed at cfg.positive_amplitude_v, independent of
    # the arbitrary rise's own endpoint (controls[-1]), which is concatenated
    # directly into it with no forced continuity.
    positive_amplitude = cfg.positive_amplitude_v
    shaped_rise = build_shaped_rise(controls, cfg.rise_time_s, cfg.sample_rate_hz, cfg.rise_basis)
    flat_top = _constant(positive_amplitude, cfg.pulse_width_s, cfg.sample_rate_hz)
    fall = _ramp(positive_amplitude, 0.0, cfg.other_ramp_s, cfg.sample_rate_hz)
    if total_work:
        # P: shaped rise, then straight down to 0 from wherever it ended.
        # U: the linear reference rise (same samples as a linear P rise).
        first_pulse = np.concatenate((shaped_rise, _ramp(shaped_rise[-1], 0.0, cfg.other_ramp_s,
                                                         cfg.sample_rate_hz)))
        linear_rise = build_shaped_rise(
            np.array([cfg.linear_minimum_voltage_v, cfg.linear_maximum_voltage_v]),
            cfg.rise_time_s, cfg.sample_rate_hz, "points")
        second_pulse = np.concatenate((linear_rise, flat_top, fall))
    else:
        first_pulse = second_pulse = np.concatenate((shaped_rise, flat_top, fall))

    reset_rise = _ramp(0.0, cfg.reset_voltage_v, cfg.other_ramp_s, cfg.sample_rate_hz)
    reset_flat = _constant(cfg.reset_voltage_v, cfg.reset_width_s, cfg.sample_rate_hz)
    reset_fall = _ramp(cfg.reset_voltage_v, 0.0, cfg.other_ramp_s, cfg.sample_rate_hz)
    reset_pulse = np.concatenate((reset_rise, reset_flat, reset_fall))

    voltage = np.concatenate((
        _constant(0.0, cfg.pre_baseline_s, cfg.sample_rate_hz),
        reset_pulse,
        _constant(0.0, cfg.gap1_s, cfg.sample_rate_hz),
        first_pulse,
        _constant(0.0, cfg.gap2_s, cfg.sample_rate_hz),
        second_pulse,
        _constant(0.0, cfg.post_baseline_s, cfg.sample_rate_hz),
    ))
    if voltage.size > cfg.maximum_arb_points:
        raise ValueError(f"ARB waveform has {voltage.size} points; limit is {cfg.maximum_arb_points}")
    timing = positive_rise_windows(cfg, total_work)
    return ArbWaveform(voltage_v=voltage, sample_rate_hz=cfg.sample_rate_hz), timing


def normalize_for_generator(voltage_v: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Encode physical volts using the waveform's required Vpp and offset."""
    samples = np.asarray(voltage_v, dtype=float)
    if not np.all(np.isfinite(samples)):
        raise ValueError("Waveform voltages must be finite")
    low, high = float(np.min(samples)), float(np.max(samples))
    if np.isclose(low, high):
        return np.zeros_like(samples), 0.02, low
    vpp = high - low
    offset = (high + low) / 2.0
    normalized = 2.0 * (samples - low) / vpp - 1.0
    return normalized, vpp, offset
