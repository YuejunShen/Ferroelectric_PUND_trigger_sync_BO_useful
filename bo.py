"""Xopt constrained-EI optimizer for the PUND rise shape, adapted from
test1_trigger_sync/bo.py: minimizes switching work subject to the measured
change of polarization staying at or above the linear-rise reference.
Mode "total_work" instead minimizes the total P-rise energy subject to the U
pulse's charge staying at most slightly above the linear-rise reference's
(see BOConfig.mode)."""

from dataclasses import dataclass, field
from contextlib import nullcontext
import sys
import numpy as np
import pandas as pd
from packaging.version import Version

from config import BOConfig, PUNDWaveformConfig

try:
    import xopt
    from xopt.generators.bayesian import ExpectedImprovementGenerator, BayesianExplorationGenerator
    from xopt.generators.bayesian.mobo import MOBOGenerator
    from xopt.vocs import VOCS
except ImportError:
    xopt = None
    ExpectedImprovementGenerator = None
    BayesianExplorationGenerator = None
    MOBOGenerator = None
    VOCS = None


if sys.platform == "win32" and xopt is not None:
    # BoTorch always asks threadpoolctl to enumerate loaded BLAS DLLs before
    # fitting. That Windows API call is intermittently unavailable on this lab
    # PC. Only disable the thread-count wrapper; optimization itself is unchanged.
    import botorch.optim.utils.timeout as _botorch_timeout

    _botorch_timeout.threadpool_limits = lambda *args, **kwargs: nullcontext()

# "linear rise": the initial-phase repeats; "linear reference": the drift
# references interleaved into the BO phase (BOConfig.reference_interval);
# "confirmation reference": one per round of the confirmation phase.
LINEAR_PHASES = ("linear rise", "linear reference", "confirmation reference")
# After BO: the top protocols re-measured ("confirmation", see
# BOConfig.confirm_top) plus their linear references. Not part of the BO
# result itself -- the plot scripts leave these rows out of "best BO row".
CONFIRMATION_PHASES = ("confirmation", "confirmation reference")


@dataclass
class BayesianRiseOptimizer:
    waveform_cfg: PUNDWaveformConfig
    bo_cfg: BOConfig
    data: pd.DataFrame = field(default_factory=pd.DataFrame, init=False)
    p_target: float | None = field(default=None, init=False)
    p_lower_bound: float | None = field(default=None, init=False)
    p_scale: float | None = field(default=None, init=False)
    work_scale: float | None = field(default=None, init=False)
    p_lower_norm_threshold: float | None = field(default=None, init=False)
    # Fraction of the target that delta_P may fall short by and still count
    # as reaching it (measurement noise, see _normalized).
    delta_p_allowance: float = field(default=0.0, init=False)
    _generator: object | None = field(default=None, init=False, repr=False)
    _rng: np.random.Generator = field(init=False, repr=False)
    # random_design="spread": shuffled target average voltages, one per random measurement.
    _spread_means_v: np.ndarray | None = field(default=None, init=False, repr=False)
    # True where an initial-phase evaluation is a linear rise: evaluation 0,
    # plus linear_repeats - 1 random slots among the random measurements.
    _linear_slots: np.ndarray = field(init=False, repr=False)
    # BO-phase evaluations measured as extra random shapes because no row met
    # the delta_P constraint yet (see propose).
    _extra_random: set = field(default_factory=set, init=False, repr=False)
    # Not None once the extra random shapes ran out with no row meeting the BO
    # bound: the constraint is lowered to the closest delta_P_NORM reached (see propose).
    _threshold_cap: float | None = field(default=None, init=False, repr=False)
    # (evaluation index, Work, delta_P -- U_charge in "total_work") of the
    # linear-rise reference; see _fit_reference.
    _reference: tuple | None = field(default=None, init=False, repr=False)
    # "total_work": BO's bound on U_charge_NORM (1 + u_charge_relative_tolerance,
    # raised by _relax_constraint if nothing reaches it).
    u_norm_threshold: float | None = field(default=None, init=False)

    def __post_init__(self):
        if ExpectedImprovementGenerator is None:
            raise RuntimeError("Xopt is required: pip install xopt")
        if Version(xopt.__version__) < Version("3.2.1"):
            raise RuntimeError(f"Xopt {xopt.__version__} is unsupported; use .\\run_in_xopt_env.ps1")
        self.input_names = [f"V{i}" for i in range(self.bo_cfg.rise_points)]
        self._total_work = self.bo_cfg.mode == "total_work"
        # The measured quantity the constraint is on, and what the linear
        # references give the target of.
        self._constraint = "U_charge" if self._total_work else "delta_P"
        self._rng = np.random.default_rng(self.bo_cfg.random_seed)
        n_initial = self.bo_cfg.linear_repeats + self.bo_cfg.initial_random_measurements
        self._linear_slots = np.zeros(n_initial, dtype=bool)
        self._linear_slots[0] = True
        later = self._rng.choice(np.arange(1, n_initial), self.bo_cfg.linear_repeats - 1, replace=False)
        self._linear_slots[later] = True

    def _make_generator(self):
        variables = {name: [self.waveform_cfg.minimum_voltage_v,
                            self.waveform_cfg.maximum_voltage_v]
                     for name in self.input_names}
        if self.bo_cfg.mode == "explore":
            # No feasibility constraint and no single objective to minimize --
            # Work_NORM and delta_P_NORM are equal-standing EXPLORE targets,
            # so the generator chases whichever untried protocol the joint GP
            # is currently most uncertain about, across both outputs at once.
            self.vocs = VOCS(
                variables=variables,
                objectives={"Work_NORM": "EXPLORE", "delta_P_NORM": "EXPLORE"},
                observables=["Work", "delta_P", "P_violation"],
            )
            generator = BayesianExplorationGenerator(vocs=self.vocs)
        elif self.bo_cfg.mode == "pareto":
            # No threshold: Work and delta_P are traded off directly. Only
            # shapes beating the reference -- the mean linear-rise Work, and
            # P_lower_bound (P_TARGET plus p_lower_relative_tolerance) -- on
            # both add hypervolume, so that part of the Pareto front is what BO maps.
            self.vocs = VOCS(
                variables=variables,
                objectives={"Work_NORM": "MINIMIZE", "delta_P_NORM": "MAXIMIZE"},
                observables=["Work", "delta_P", "P_violation"],
            )
            generator = MOBOGenerator(
                vocs=self.vocs,
                reference_point={"Work_NORM": 1.0, "delta_P_NORM": self.p_lower_norm_threshold},
            )
        elif self._total_work:
            if self.bo_cfg.constraint_transform == "log_deficit":
                constraint = {"U_excess_LOG": ["LESS_THAN", float(self._log_excess(self.u_norm_threshold))]}
            else:
                constraint = {"U_charge_NORM": ["LESS_THAN", self.u_norm_threshold]}
            self.vocs = VOCS(
                variables=variables,
                objectives={"Work_NORM": "MINIMIZE"},
                constraints=constraint,
                observables=["Work", "U_charge"],
            )
            generator = ExpectedImprovementGenerator(vocs=self.vocs)
        else:
            if self.bo_cfg.constraint_transform == "log_deficit":
                # Same feasibility rule (P_lower_NORM >= threshold), expressed
                # on the stretched scale -- see BOConfig.constraint_transform.
                constraint = {"P_deficit_LOG": ["LESS_THAN", float(self._log_deficit(self.p_lower_norm_threshold))]}
            else:
                constraint = {"P_lower_NORM": ["GREATER_THAN", self.p_lower_norm_threshold]}
            self.vocs = VOCS(
                variables=variables,
                objectives={"Work_NORM": "MINIMIZE"},
                constraints=constraint,
                observables=["Work", "delta_P", "delta_P_NORM", "P_violation"],
            )
            generator = ExpectedImprovementGenerator(vocs=self.vocs)
        generator.gp_constructor.use_low_noise_prior = self.bo_cfg.use_low_noise_prior
        generator.numerical_optimizer.n_restarts = self.bo_cfg.n_restarts
        generator.numerical_optimizer.max_iter = self.bo_cfg.max_iter
        generator.numerical_optimizer.max_time = self.bo_cfg.max_time_s
        self._generator = generator

    def _log_deficit(self, delta_p_norm):
        """log(max(1 + c - delta_P_NORM, c / 10)): decreasing in delta_P_NORM,
        stretched near saturation; above 1 + 0.9 c (comfortably feasible) it is flat."""
        c = self.bo_cfg.constraint_log_offset
        return np.log(np.maximum(1.0 + c - np.asarray(delta_p_norm, dtype=float), c / 10.0))

    def _log_excess(self, u_charge_norm):
        """"total_work": log(max(U_charge_NORM - 1 + c, c / 10)), _log_deficit
        mirrored -- increasing in U_charge_NORM, stretched near the fully
        switched floor (~1); below 1 - 0.9 c it is flat."""
        c = self.bo_cfg.constraint_log_offset
        return np.log(np.maximum(np.asarray(u_charge_norm, dtype=float) - 1.0 + c, c / 10.0))

    def _linear_shape(self):
        return np.linspace(self.waveform_cfg.linear_minimum_voltage_v,
                           self.waveform_cfg.linear_maximum_voltage_v,
                           self.bo_cfg.rise_points)

    def _is_reference(self, evaluation):
        """True for a BO-phase evaluation that is a drift-reference linear
        rise: one after every reference_interval BO steps."""
        interval = self.bo_cfg.reference_interval
        after_initial = evaluation - self._linear_slots.size
        return interval > 0 and after_initial >= 0 and (after_initial + 1) % (interval + 1) == 0

    def propose(self):
        count = len(self.data)
        low, high = (self.waveform_cfg.minimum_voltage_v,
                     self.waveform_cfg.maximum_voltage_v)
        if count < self._linear_slots.size:
            if self._linear_slots[count]:
                return self._linear_shape()
            if self.bo_cfg.random_design == "spread":
                random_index = int(np.count_nonzero(~self._linear_slots[:count]))
                return self._spread_shape(random_index, low, high)
            return self._rng.uniform(low, high, self.bo_cfg.rise_points)
        if self._is_reference(count):
            return self._linear_shape()
        if self.bo_cfg.mode in ("optimize", "total_work") and not self._has_feasible():
            # Constrained EI needs at least one feasible row; Xopt raises otherwise.
            if len(self._extra_random) >= self.bo_cfg.max_extra_random_measurements:
                self._relax_constraint()
                inputs = self._generator.generate(1)[0]
                return np.array([inputs[name] for name in self.input_names], dtype=float)
            self._extra_random.add(count)
            print(f"No feasible point yet -- extra random measurement "
                  f"{len(self._extra_random)}/{self.bo_cfg.max_extra_random_measurements}")
            if self.bo_cfg.random_design == "spread":
                # Same level distribution as the spread design, denser toward high voltage.
                return self._shape_with_mean(low + (high - low) * np.sqrt(self._rng.uniform()), low, high)
            return self._rng.uniform(low, high, self.bo_cfg.rise_points)
        inputs = self._generator.generate(1)[0]
        return np.array([inputs[name] for name in self.input_names], dtype=float)

    def _relax_constraint(self):
        """No searched shape met the BO bound even after the extra random
        shapes (e.g. the linear rise already switches everything): lower the
        bound to the closest delta_P_NORM reached so far, so constrained EI can
        run and searches for lower Work at that switching."""
        searched = self.data[~self.data["phase"].isin(LINEAR_PHASES + CONFIRMATION_PHASES)]
        if self._total_work:
            self._threshold_cap = float(searched["U_charge_NORM"].min())
            self.u_norm_threshold = max(self.u_norm_threshold, self._threshold_cap)
            print(f"No shape met the BO bound after {len(self._extra_random)} extra random shapes -- "
                  f"raising it to the closest reached, U_charge_NORM <= {self.u_norm_threshold:.5f}")
            self._make_generator()
            self._generator.add_data(self.data)
            return
        self._threshold_cap = float(searched["P_lower_NORM"].max())
        self.p_lower_norm_threshold = min(self.p_lower_norm_threshold, self._threshold_cap)
        print(f"No shape met the BO bound after {len(self._extra_random)} extra random shapes -- "
              f"lowering it to the closest reached, delta_P_NORM >= {self.p_lower_norm_threshold:.5f}")
        self._make_generator()
        self._generator.add_data(self.data)

    def _spread_shape(self, index, low, high):
        """Random shape whose average voltage is the index-th of N levels
        across [low, high], denser toward high voltage (probability of a level
        proportional to its height above low), shuffled so slow device drift
        is not correlated with voltage. Uniform random voltages average out to
        ~mid-range in many dimensions; this instead shows the GP shapes from
        barely switching to fully switched. The shape's deviations from its
        average are shrunk, never clipped, so it stays in bounds with its
        average exactly on target. For "bernstein" the control average is
        exactly the rise's time-average voltage."""
        n_random = self.bo_cfg.initial_random_measurements
        if self._spread_means_v is None:
            levels = low + (high - low) * np.sqrt((np.arange(n_random) + 0.5) / n_random)
            self._spread_means_v = self._rng.permutation(levels)
        return self._shape_with_mean(self._spread_means_v[index], low, high)

    def _shape_with_mean(self, target, low, high):
        """Random shape with average voltage exactly target (see _spread_shape)."""
        deviation =self._rng.uniform(low, high, self.bo_cfg.rise_points)
        deviation -= deviation.mean()
        room_up = (high - target) / deviation.max() if deviation.max() > 0 else np.inf
        room_down = (target - low) / -deviation.min() if deviation.min() < 0 else np.inf
        shape = target + deviation * min(1.0, room_up, room_down)
        # Removes only floating-point overshoot (~1e-16 V) at a bound, which
        # waveform.build_pund_waveform's exact range check would reject.
        return np.clip(shape, low, high)

    def observe(self, proposed_voltages_v, work_j, delta_p_c_per_m2, u_charge=None, p_rise_charge=None):
        # The GP is fit against what was proposed/commanded, not the
        # independently measured-at-knot-times voltage (see measurement.py's
        # Measurement.measured_control_voltages_v) -- otherwise measurement
        # noise on the inputs would corrupt the surrogate model's input space.
        protocol = np.asarray(proposed_voltages_v, dtype=float)
        if protocol.shape != (self.bo_cfg.rise_points,):
            raise ValueError("Proposed voltage control-point count does not match Xopt")
        n_initial = self._linear_slots.size
        evaluation = len(self.data)
        if evaluation < n_initial and self._linear_slots[evaluation]:
            # The linear_repeats linear rises: evaluation 0, then scattered
            # among the random measurements, so slow drift over the initial
            # phase averages into the target.
            phase = "linear rise"
            phase_evaluation = int(np.count_nonzero(self._linear_slots[:evaluation]))
        elif evaluation < n_initial:
            phase = "random initial"
            phase_evaluation = int(np.count_nonzero(~self._linear_slots[:evaluation])) + 1
        else:
            if self._is_reference(evaluation):
                phase = "linear reference"
            elif evaluation in self._extra_random:
                phase = "random initial"
            else:
                phase = "BO optimization"
            phase_evaluation = int(np.count_nonzero(self.data["phase"] == phase)) + 1
        self._append(protocol, work_j, delta_p_c_per_m2, u_charge, p_rise_charge, phase, phase_evaluation)
        if evaluation == n_initial - 1 or phase == "linear reference":
            # Initial phase over, or the drift reference just moved: hand
            # every (re)normalized row to a fresh generator.
            self._make_generator()
            self._generator.add_data(self.data)
        elif evaluation >= n_initial:
            self._generator.add_data(self.data.loc[[evaluation]])
        return self.data.loc[evaluation].to_dict()

    def _append(self, protocol, work_j, delta_p_c_per_m2, u_charge, p_rise_charge, phase, phase_evaluation,
                candidate=None):
        evaluation = len(self.data)
        row = dict(zip(self.input_names, protocol))
        row.update({"Work": float(work_j), "delta_P": float(delta_p_c_per_m2),
                    "phase": phase, "phase_evaluation": phase_evaluation, "candidate": candidate})
        if self._total_work:
            row.update({"U_charge": float(u_charge), "P_rise_charge": float(p_rise_charge)})
        self.data = pd.concat([self.data, pd.DataFrame([row], index=[evaluation])])
        if phase in LINEAR_PHASES:
            self._fit_reference()
        # A new linear rise moves the reference of earlier rows too, so every
        # row is renormalized; between linear rises this changes only the new one.
        self.data = self._normalized(self.data)

    def confirmation_candidates(self):
        """Up to confirm_top distinct protocols to re-measure (linear rises
        excluded), numbered 1, 2, ... in a "candidate" column, with
        "source_evaluation" (the row each came from) and "selected_by":
        first those whose delta_P reached the target itself ("feasible",
        delta_P >= P_target -- not the BO bound, whose tolerance only steers
        proposals), lowest Work first; if there are fewer than confirm_top,
        the rest from those below the target only within the measurement
        noise ("delta_P_ok", see _normalized) that still need less Work than
        the linear rise, closest to the target first."""
        rows = self.data[~self.data["phase"].isin(LINEAR_PHASES + CONFIRMATION_PHASES)]
        feasible = rows["feasible"].astype(bool)
        if self._total_work:
            # One rule only: U_charge <= reference * (1 + u_charge_relative_tolerance).
            rows = rows[feasible].sort_values("Work_NORM").assign(
                selected_by=f"U_charge <= linear * {1 + self.bo_cfg.u_charge_relative_tolerance:g}")
        else:
            reached = rows[feasible].sort_values("Work_NORM").assign(selected_by="delta_P >= target")
            near = rows[~feasible & rows["delta_P_ok"].astype(bool) & (rows["Work_NORM"] < 1.0)]
            near = near.sort_values("delta_P_NORM", ascending=False).assign(
                selected_by=f"within noise below target (<= {100 * self.delta_p_allowance:.3f} %), Work < linear")
            rows = pd.concat([reached, near])
        rows = rows[~rows[self.input_names].round(6).duplicated()].head(self.bo_cfg.confirm_top)
        return rows.assign(source_evaluation=rows.index,
                           candidate=np.arange(1, len(rows) + 1)).reset_index(drop=True)

    def confirmation_plan(self, candidates):
        """(protocol, candidate number or None for a linear rise) in measuring
        order: confirm_repeats rounds of one linear rise plus every candidate
        in a freshly shuffled order (so neither drift nor what was applied just
        before favors one candidate), then a closing linear rise so the last
        round has a reference on both sides."""
        protocols = candidates[self.input_names].to_numpy(dtype=float)
        plan = []
        for _ in range(self.bo_cfg.confirm_repeats):
            plan.append((self._linear_shape(), None))
            for index in self._rng.permutation(len(candidates)):
                plan.append((protocols[index], int(candidates["candidate"].iloc[index])))
        plan.append((self._linear_shape(), None))
        return plan

    def observe_confirmation(self, proposed_voltages_v, work_j, delta_p_c_per_m2, candidate,
                             u_charge=None, p_rise_charge=None):
        """Record one confirmation-phase measurement (candidate None: its
        linear reference). The BO generator is not updated any more."""
        phase = "confirmation reference" if candidate is None else "confirmation"
        phase_evaluation = int(np.count_nonzero(self.data["phase"] == phase)) + 1
        self._append(np.asarray(proposed_voltages_v, dtype=float), work_j, delta_p_c_per_m2,
                     u_charge, p_rise_charge, phase, phase_evaluation, candidate)
        return self.data.iloc[-1].to_dict()

    def confirmation_summary(self, candidates):
        """One row per candidate: its single BO measurement next to the mean
        and spread of its confirmation repeats, ranked best first -- lowest
        mean Work_NORM among candidates whose mean delta_P_NORM reaches the
        target minus the measurement noise (1 - delta_p_allowance, the same
        tolerance as candidate selection), then the ones that do not.
        "total_work": U_charge_NORM instead, meeting the target when its mean
        is <= 1 + u_charge_relative_tolerance.
        Renormalized against the final reference, so call it after the last
        measurement."""
        repeats = self.data[self.data["phase"] == "confirmation"]
        repeats = repeats.assign(candidate=repeats["candidate"].astype(int))
        source = self.data.loc[candidates["source_evaluation"]]
        norm = f"{self._constraint}_NORM"
        summary = candidates[["candidate", "source_evaluation", "selected_by", *self.input_names]].assign(
            bo_Work_NORM=source["Work_NORM"].to_numpy(),
            **{f"bo_{norm}": source[norm].to_numpy()})
        grouped = repeats.groupby("candidate")
        stats = pd.DataFrame({
            "n": grouped.size(),
            "Work_NORM_mean": grouped["Work_NORM"].mean(),
            "Work_NORM_std": grouped["Work_NORM"].std(),
            f"{norm}_mean": grouped[norm].mean(),
            f"{norm}_std": grouped[norm].std(),
            "feasible_fraction": grouped["feasible"].mean(),
        })
        summary = summary.join(stats, on="candidate")
        summary["Work_NORM_sem"] = summary["Work_NORM_std"] / np.sqrt(summary["n"])
        summary["work_reduction_pct"] = 100.0 * (1.0 - summary["Work_NORM_mean"])
        if self._total_work:
            summary["U_charge_NORM_limit"] = 1.0 + self.bo_cfg.u_charge_relative_tolerance
            summary["meets_target"] = summary["U_charge_NORM_mean"] <= summary["U_charge_NORM_limit"]
        else:
            summary["delta_P_NORM_floor"] = 1.0 - self.delta_p_allowance
            summary["meets_target"] = summary["delta_P_NORM_mean"] >= summary["delta_P_NORM_floor"]
        summary = summary.sort_values(["meets_target", "Work_NORM_mean"], ascending=[False, True])
        return summary.assign(rank=np.arange(1, len(summary) + 1)).reset_index(drop=True)

    @property
    def extra_random_measurements(self):
        """Extra random shapes measured so far (on top of BOConfig.total_measurements)."""
        return len(self._extra_random)

    def _has_feasible(self):
        """True if any row meets the BO delta_P constraint, by Xopt's own rule
        (P_lower_NORM >= p_lower_norm_threshold; "total_work": U_charge_NORM
        <= u_norm_threshold)."""
        if self._total_work:
            return bool((self.data["U_charge_NORM"] <= self.u_norm_threshold).any())
        return bool((self.data["P_lower_NORM"] >= self.p_lower_norm_threshold).any())

    def _fit_reference(self):
        """Linear-rise reference Work and delta_P (P_TARGET) as a function of
        evaluation index. reference_interval = 0: the mean of every linear rise
        so far, so initial-phase rows are final once the initial phase ends.
        Otherwise a centered mean of reference_window consecutive linear rises,
        interpolated between them and held flat after the newest one, so each
        row is compared against the device as it was when it was measured."""
        linear = self.data[self.data["phase"].isin(LINEAR_PHASES)]
        work = linear["Work"].to_numpy(dtype=float)
        delta_p = linear[self._constraint].to_numpy(dtype=float)
        if self.bo_cfg.reference_interval == 0:
            evaluations, work, delta_p = np.zeros(1), np.array([work.mean()]), np.array([delta_p.mean()])
        else:
            evaluations = linear.index.to_numpy(dtype=float)
            work = _centered_mean(work, self.bo_cfg.reference_window)
            delta_p = _centered_mean(delta_p, self.bo_cfg.reference_window)
        self._reference = (evaluations, work, delta_p)
        self._set_target(float(work[-1]), float(delta_p[-1]))

    def _set_target(self, work_j, delta_p):
        """Newest reference. p_lower_relative_tolerance shifts the BO boundary
        relative to P_TARGET, as a fraction of |P_TARGET|: negative LOOSENS,
        positive TIGHTENS, 0.0 puts it exactly at P_TARGET ("optimize": the
        feasibility bound; "pareto": the reference delta_P). Normalized, that
        boundary is the same for every row however far the reference drifts.
        "total_work": delta_p is the reference U_charge; only the Work scale
        and u_norm_threshold are set."""
        if self._total_work:
            self.work_scale = abs(work_j) if work_j != 0.0 else 1.0
            self.u_norm_threshold = 1.0 + self.bo_cfg.u_charge_relative_tolerance
            if self._threshold_cap is not None:  # raised by _relax_constraint
                self.u_norm_threshold = max(self.u_norm_threshold, self._threshold_cap)
            return
        self.p_target = delta_p
        self.p_lower_bound = self.p_target + self.bo_cfg.p_lower_relative_tolerance * abs(self.p_target)
        self.p_scale = abs(self.p_target) if self.p_target != 0.0 else 1.0
        self.work_scale = abs(work_j) if work_j != 0.0 else 1.0
        self.p_lower_norm_threshold = self.p_lower_bound / self.p_scale
        if self._threshold_cap is not None:  # lowered by _relax_constraint
            self.p_lower_norm_threshold = min(self.p_lower_norm_threshold, self._threshold_cap)

    def _normalized(self, data):
        """data with every target/normalized column filled in against each
        row's own reference (see _fit_reference)."""
        evaluations, work_reference, p_reference = self._reference
        at = data.index.to_numpy(dtype=float)
        if self._total_work:
            return self._normalized_total_work(data, at, evaluations, work_reference, p_reference)
        p_target = np.interp(at, evaluations, p_reference)
        work_target = np.interp(at, evaluations, work_reference)
        p_scale = np.where(p_target != 0.0, np.abs(p_target), 1.0)
        work_scale = np.where(work_target != 0.0, np.abs(work_target), 1.0)
        p_lower_bound = p_target + self.bo_cfg.p_lower_relative_tolerance * np.abs(p_target)
        delta_p = data["delta_P"].to_numpy(dtype=float)
        delta_p_norm = delta_p / p_scale
        # Measurement noise: the s.d. of the repeated linear rises' delta_P_NORM
        # (drift normalized out). Within confirm_noise_sd of it below the target
        # a row is "delta_P_ok": indistinguishable from reaching it.
        noise = pd.Series(delta_p_norm[data["phase"].isin(LINEAR_PHASES).to_numpy()]).std()
        self.delta_p_allowance = self.bo_cfg.confirm_noise_sd * (0.0 if np.isnan(noise) else float(noise))
        return data.assign(
            Work_NORM=data["Work"].to_numpy(dtype=float) / work_scale,
            delta_P_NORM=delta_p_norm,
            P_target=p_target,
            P_lower_bound=p_lower_bound,
            P_violation=np.maximum(p_lower_bound - delta_p, 0.0),
            P_lower=delta_p,
            P_lower_NORM=delta_p_norm,
            P_deficit_LOG=self._log_deficit(delta_p_norm),
            P_SCALE=p_scale,
            WORK_SCALE=work_scale,
            # "feasible" reports whether delta_P reached the true physical
            # target, independent of p_lower_relative_tolerance -- that
            # tolerance only shifts what the BO constraint itself searches
            # for (p_lower_bound above), it does not redefine what counts as
            # a successful result for reporting.
            feasible=delta_p >= p_target,
            P_noise_floor=p_target * (1.0 - self.delta_p_allowance),
            delta_P_ok=delta_p_norm >= 1.0 - self.delta_p_allowance,
        )

    def _normalized_total_work(self, data, at, evaluations, work_reference, u_reference):
        """_normalized for "total_work": Work and U_charge against each row's
        own linear-rise reference. feasible uses u_charge_relative_tolerance
        itself; BO's bound (u_norm_threshold) only differs from it once raised
        by _relax_constraint."""
        work_target = np.interp(at, evaluations, work_reference)
        u_target = np.interp(at, evaluations, u_reference)
        work_scale = np.where(work_target != 0.0, np.abs(work_target), 1.0)
        u_scale = np.where(u_target != 0.0, np.abs(u_target), 1.0)
        u_charge_norm = data["U_charge"].to_numpy(dtype=float) / u_scale
        limit = 1.0 + self.bo_cfg.u_charge_relative_tolerance
        return data.assign(
            Work_NORM=data["Work"].to_numpy(dtype=float) / work_scale,
            U_charge_NORM=u_charge_norm,
            U_target=u_target,
            U_limit=u_target * limit,
            U_excess_LOG=self._log_excess(u_charge_norm),
            U_SCALE=u_scale,
            WORK_SCALE=work_scale,
            feasible=u_charge_norm <= limit,
        )


def _centered_mean(values, window):
    """Mean of the window values centered on each one, truncated at the ends."""
    half = window // 2
    return np.array([values[max(0, i - half):i - half + window].mean() for i in range(values.size)])
