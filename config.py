"""Configuration for the PUND rise-shape optimization experiment."""

import dataclasses
from dataclasses import dataclass, field
import datetime as dt
import time
from pathlib import Path


@dataclass(frozen=True)
class InstrumentConfig:
    function_generator_address: str = "USB0::0x0957::0x2707::MY57301577::INSTR"
    oscilloscope_address: str = "USB0::0x0957::0x9005::MY50140103::INSTR"
    function_generator_timeout_ms: int = 100_000
    oscilloscope_timeout_ms: int = 100_000
    current_channel: int = 1
    voltage_channel: int = 2
    trigger_channel: int = 3
    voltage_scale_factor: float = 1.0
    current_scale_v_per_div: float = 0.02
    voltage_scale_v_per_div: float = 1
    current_offset_v: float = 0.0
    voltage_offset_v: float = 0.0
    trigger_scale_v_per_div: float = 1.0
    trigger_offset_v: float = 0.0
    trigger_level_v: float = 0.5
    average_enabled: bool = True
    average_count: int = 256
    scope_time_step_s: float = 1e-9


@dataclass(frozen=True)
class DeviceConfig:
    device_name: str = "BTO_PLD219_2"
    electrode_area_m2: float = (20e-6) ** 2
    current_preamplifier_gain_a_per_v: float = 1.0 / 50.0
    use_current_amplifier: bool = False
    # True: subtract the sense-resistor IR drop from the measured voltage (used for Work).
    correct_voltage_for_sense_resistor: bool = True
    current_sense_resistor_ohm: float = 50.0

    @property
    def effective_current_gain_a_per_v(self) -> float:
        return self.current_preamplifier_gain_a_per_v * (2.0 if self.use_current_amplifier else 1.0)


@dataclass(frozen=True)
class PUNDWaveformConfig:
    sample_rate_hz: float = 100e6
    # AWG ARB filter (FUNC:ARB:FILT): "STEP" (33511B default, no overshoot, slowest
    # edges ~20 ns), "NORM" (fastest edges ~10 ns, some overshoot), "OFF" (no
    # filter, ~10 ns edges; the AWG then refuses sample_rate_hz above 62.5e6).
    arb_filter: str = "STEP"
    pulse_width_s: float = 2e-6  # P and U flat top (always identical); "total_work" mode: U only
    # Reset (negative) pulse flat top, independent of the P/U width.
    # None = 2 * pulse_width_s (the behaviour before this setting existed).
    reset_pulse_width_s: float | None = 4e-6
    rise_time_s: float = 1e-6  # tau: the BO-shaped P/U rise
    other_ramp_time_s: float | None = 10e-9  # reset rise/fall and P/U falls; None = rise_time_s
    pre_baseline_s: float = 2e-6
    post_baseline_s: float = 2e-6
    gap1_s: float = 1e-6
    gap2_s: float = 1e-6
    # One amplitude for the whole PUND: the P/U flat top (+), the reset pulse
    # (-), and the end of the linear reference rise (+) -- see the properties
    # below. Must fully pole the device.
    amplitude_v: float = 1.2
    rise_basis: str = "points"  # "points" (linear interpolation) or "bernstein" (polynomial)
    linear_minimum_voltage_v: float = 0.0
    minimum_voltage_v: float = -0.0  # BO lower bound
    maximum_voltage_v: float = 1.3  # BO upper bound
    safety_max_voltage_v: float = 2.0  # hard ceiling, independent of the BO search bounds
    maximum_arb_points: int = 1_000_000

    def __post_init__(self):
        if self.amplitude_v <= 0.0:
            raise ValueError("amplitude_v must be positive")
        if self.rise_basis not in ("points", "bernstein"):
            raise ValueError(f"Unknown rise_basis {self.rise_basis!r}")
        if self.other_ramp_time_s is not None and self.other_ramp_time_s <= 0.0:
            raise ValueError("other_ramp_time_s must be positive (or None to reuse rise_time_s)")
        if self.reset_pulse_width_s is not None and self.reset_pulse_width_s <= 0.0:
            raise ValueError("reset_pulse_width_s must be positive (or None for 2 * pulse_width_s)")
        allowed_max = max(self.linear_maximum_voltage_v, self.maximum_voltage_v)
        allowed_min = min(self.linear_minimum_voltage_v, self.minimum_voltage_v)
        if (allowed_max > self.safety_max_voltage_v
                or -allowed_min > self.safety_max_voltage_v
                or -self.reset_voltage_v > self.safety_max_voltage_v
                or self.positive_amplitude_v > self.safety_max_voltage_v):
            raise ValueError("linear/BO/reset/positive-amplitude voltage exceeds safety_max_voltage_v")

    @classmethod
    def from_saved(cls, saved: dict) -> "PUNDWaveformConfig":
        """Rebuild from a run_config_*.json "waveform" entry. Older runs saved
        positive_amplitude_v / reset_voltage_v / linear_maximum_voltage_v
        separately; positive_amplitude_v becomes amplitude_v and the other
        two are dropped (the replot scripts only need the timing)."""
        saved = dict(saved)
        if "positive_amplitude_v" in saved:
            saved.setdefault("amplitude_v", saved["positive_amplitude_v"])
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in saved.items() if key in names})

    @property
    def positive_amplitude_v(self) -> float:
        """P/U flat top."""
        return self.amplitude_v

    @property
    def reset_voltage_v(self) -> float:
        """Reset pulse (negative)."""
        return -self.amplitude_v

    @property
    def linear_maximum_voltage_v(self) -> float:
        """End of the linear reference rise, so it meets the flat top with no jump."""
        return self.amplitude_v

    @property
    def reset_width_s(self) -> float:
        """Reset flat-top width actually used (reset_pulse_width_s, or 2 * pulse_width_s if None)."""
        return 2.0 * self.pulse_width_s if self.reset_pulse_width_s is None else self.reset_pulse_width_s

    @property
    def other_ramp_s(self) -> float:
        """Non-P/U-rise ramp time actually used (other_ramp_time_s, or rise_time_s if None)."""
        return self.rise_time_s if self.other_ramp_time_s is None else self.other_ramp_time_s


@dataclass(frozen=True)
class BOConfig:
    # "optimize": minimize Work subject to delta_P >= linear-rise target (constrained EI)
    # "pareto":   minimize Work and maximize delta_P together, no threshold;
    #             pick the result from the Pareto front plot at the end
    # "explore":  map Work and delta_P over the search space, no optimization
    # "total_work": minimize the TOTAL energy into the device during the P rise,
    #             Work = integral(V * I_P dt) -- switching + capacitive charging +
    #             leakage, no U subtraction -- subject to U_charge <= linear-rise
    #             reference * (1 + u_charge_relative_tolerance). P is the shaped
    #             rise then straight down to 0 (no flat top); U is always the
    #             linear rise + flat top, and U_charge = integral(I_U dt) / area
    #             over U's rise + flat top. Extra U charge over the linear
    #             reference = polarization P left unswitched (see waveform.py).
    mode: str = "total_work"
    rise_points: int = 10  # number of BO voltages describing the rise
    # linear-rise measurements averaged into the target: the first, the rest at random among the random runs
    linear_repeats: int = 10
    initial_random_measurements: int = 30
    # "uniform": every voltage random in the BO range (average voltage clusters mid-range)
    # "spread":  random shapes whose average voltages span the whole BO range, more often high, in random order
    random_design: str = "spread"
    # "optimize": while no row meets the delta_P constraint, Xopt cannot run
    # constrained EI, so BO measures extra random shapes (logged as "random
    # initial", added on top of bo_steps) until one does. This many at most;
    # then the constraint is lowered to the closest delta_P reached and BO goes on.
    max_extra_random_measurements: int = 300
    bo_steps: int = 250
    # "optimize": after the BO steps, re-measure the confirm_top lowest-Work
    # distinct protocols with delta_P >= target (the target itself, not the
    # BO bound) confirm_repeats times each (one linear reference per round,
    # candidates in shuffled order) and rank them by mean Work -- a single
    # noisy measurement's minimum is biased low. Adds
    # confirm_repeats * (confirm_top + 1) + 1 measurements. 0 = skip.
    confirm_top: int = 5
    confirm_repeats: int = 5
    # Too few protocols with delta_P >= target: the rest of confirm_top may
    # come from those below it by at most this many standard deviations of
    # the repeated linear rises' delta_P (the measurement noise), closest
    # first, if they need less Work than linear. 0 = never below the target.
    confirm_noise_sd: float = 2.0
    # Drift correction: one extra linear rise after every this many BO steps
    # (added on top of bo_steps); every row is then normalized against the
    # linear rises measured around it instead of the initial-phase mean.
    # 0 = off (target fixed by the initial linear repeats).
    reference_interval: int = 10
    # Linear rises averaged into each point of the drift reference (centered, in time order)
    reference_window: int = 5
    # "optimize": BO's constraint is delta_P >= target * (1 + this), so its
    # proposals land above the target with margin; which protocols count
    # (confirmation candidates, "feasible") uses the target itself.
    # "pareto": reference delta_P = target * (1 + this)
    p_lower_relative_tolerance: float = 1e-3
    # "total_work": a protocol is feasible (BO constraint, "feasible" column,
    # confirmation candidates and ranking) if its U_charge is at most this
    # fraction above the linear-rise reference's. On BTO_PLD219_2 (1 us, 1.2 V)
    # U_charge repeats to ~0.1 %, and 1 % of the polarization left unswitched
    # raises it by ~5 %.
    u_charge_relative_tolerance: float = 0.01
    random_seed: int = field(default_factory=lambda: time.time_ns() % (2**32))
    n_restarts: int = 5
    max_iter: int = 100
    use_low_noise_prior: bool = True  # True: GP assumes near-noiseless data (September behaviour)
    # What the GP models for the delta_P constraint ("optimize" only;
    # "total_work" applies the same idea to U_charge_NORM, mirrored:
    # log(max(U_charge_NORM - 1 + c, c / 10))):
    # "linear": delta_P_NORM itself. It saturates at ~1, so a GP fit across
    #   the whole 0.3-1.0 range cannot resolve the few 0.1 % that separate
    #   feasible from not near saturation (1.47 us: 1-3 % prediction error).
    # "log_deficit": log(max(1 + c - delta_P_NORM, c / 10)), c =
    #   constraint_log_offset -- stretches the region near saturation, so
    #   0.996 vs 1.001 is a large difference for the GP, not a tiny one.
    #   On hardware at 1.47 us: 18-22 % and one failed run (-31 %) with
    #   "linear" vs 16-20.5 % in all three runs with "log_deficit".
    constraint_transform: str = "log_deficit"
    constraint_log_offset: float = 0.01
    max_time_s: float | None = None  # None avoids Botorch's Windows threadpoolctl timeout wrapper

    def __post_init__(self):
        if self.rise_points < 2:
            raise ValueError("rise_points must be at least 2")
        if self.linear_repeats < 1:
            raise ValueError("linear_repeats must be at least 1")
        if self.mode not in ("optimize", "explore", "pareto", "total_work"):
            raise ValueError(f"mode must be 'optimize', 'explore', 'pareto' or 'total_work', got {self.mode!r}")
        if self.random_design not in ("uniform", "spread"):
            raise ValueError(f"random_design must be 'uniform' or 'spread', got {self.random_design!r}")
        if self.max_extra_random_measurements < 0:
            raise ValueError("max_extra_random_measurements must be >= 0")
        if self.confirm_top < 0 or self.confirm_repeats < 1:
            raise ValueError("confirm_top must be >= 0 and confirm_repeats >= 1")
        if self.confirm_noise_sd < 0:
            raise ValueError("confirm_noise_sd must be >= 0")
        if self.constraint_transform not in ("linear", "log_deficit"):
            raise ValueError(f"constraint_transform must be 'linear' or 'log_deficit', got {self.constraint_transform!r}")
        if self.constraint_log_offset <= max(self.p_lower_relative_tolerance, 0.0):
            raise ValueError("constraint_log_offset must exceed p_lower_relative_tolerance")
        if self.u_charge_relative_tolerance < 0:
            raise ValueError("u_charge_relative_tolerance must be >= 0")
        if self.reference_interval < 0:
            raise ValueError("reference_interval must be >= 0 (0 = no drift correction)")
        if self.reference_window < 1:
            raise ValueError("reference_window must be at least 1")

    @property
    def reference_measurements(self) -> int:
        """Linear references interleaved into the BO phase (one after each full block)."""
        return self.bo_steps // self.reference_interval if self.reference_interval else 0

    @property
    def total_measurements(self) -> int:
        return (self.linear_repeats + self.initial_random_measurements + self.bo_steps
                + self.reference_measurements)


@dataclass(frozen=True)
class ExperimentConfig:
    instruments: InstrumentConfig = field(default_factory=InstrumentConfig)
    waveform: PUNDWaveformConfig = field(default_factory=PUNDWaveformConfig)
    bo: BOConfig = field(default_factory=BOConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    run_timestamp: str = field(
        default_factory=lambda: dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    data_mother_path: Path = field(
        default_factory=lambda: Path(r"D:\Ferroelectric_BTO_optimization") / dt.datetime.now().strftime("%Y%m%d")
    )
    scope_capture_periods: int = 1  # AWG periods captured and averaged per measurement
    output_on_wait_s: float = 0.05
    # Linear-rise repeats before measuring, to settle the device ("pareto" also uses them as reference)
    warmup_repeats: int = 150
    # Extra linear-rise repeats once per program launch, before the first
    # run's (or block's) warmup_repeats -- wakes up a device left undriven for days.
    initial_warmup_repeats: int = 500
    # True: keep every warm-up measurement (trace/rise CSVs + a Work/delta_P
    # table) in the run folder's warmup/ subfolder, ~1.2 MB each.
    save_warmup: bool = True
    enable_control_panel: bool = True
    # True: measurements/BO steps run on a worker thread so the panel stays
    # clickable, but the Tk window then shares the process with a second
    # thread (tcl86t.dll crash in the 10/30 sweep). False: everything on the
    # main thread -- the panel shows "Not Responding" during each step but
    # updates between them, and "Stop safely" still works. Keep False for
    # long unattended sweeps.
    responsive_control_panel: bool = False
    sweep_tag: str = ""  # set by run_parameter_sweep.py

    @property
    def output_directory(self) -> Path:
        time_of_day = self.run_timestamp.split("_")[1][:4]
        suffix = f"_{self.sweep_tag}" if self.sweep_tag else ""
        return self.data_mother_path / f"BO_pund_rise_{self.device.device_name}_{time_of_day}{suffix}"

    @property
    def history_file(self) -> Path:
        return self.output_directory / f"bo_history_{self.run_timestamp}.csv"
