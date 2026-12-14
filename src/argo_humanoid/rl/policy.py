"""Standalone 30 Hz ONNX RL policy runner for the physical Argo humanoid.

Loads the deployment contract JSON (e.g., ``argo_sim2real_30hz.json``) and paired
ONNX model (``argo_sim2real_30hz.onnx`` with baked-in ``EmpiricalNormalization``),
verifies numerical parity on the zero-observation vector before enabling torque,
ramps smoothly into ``default_joint_pos``, and executes a deterministic fixed-rate
closed-loop over ``ArgoRobotInterface`` with full hardware safety supervision.

Observation contract (39-D, raw unnormalized — normalized inside the ONNX graph):
- ``[0:3]``   ``base_ang_vel`` (rad/s, torso FLU body frame)
- ``[3:6]``   ``projected_gravity`` (unit vector, ``(0, 0, -1)`` upright)
- ``[6:9]``   ``velocity_commands`` (``[vx (m/s), vy (m/s), wz (rad/s)]``)
- ``[9:19]``  ``joint_pos_rel = q_meas - default_joint_pos`` (``joint_names`` order)
- ``[19:29]`` ``joint_vel`` (rad/s, raw ``dq/dt`` with ``vel_filter_alpha = 1.0``)
- ``[29:39]`` ``last_action`` (raw pre-scale policy output from prior step; zeros on step 0)

Action formula:
``q_target[i] = default_joint_pos[i] + action_scale * action[i]`` sent at ``time_ms = 0``.
"""

from __future__ import annotations

import io
import json
import math
import select
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, TextIO, runtime_checkable

from ..math_utils import quat_to_euler_deg
from .interface import ArgoRobotInterface, SafetyViolation
from .state import USD_JOINT_ORDER, PhysicalObservation

_DEFAULT_SIM2REAL_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch",
    "left_hip_roll",
    "left_knee_pitch",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_knee_pitch",
    "right_ankle_pitch",
    "right_ankle_roll",
)

_DEFAULT_SIM2REAL_POS: dict[str, float] = {
    "left_hip_pitch": -0.2,
    "left_hip_roll": 0.0,
    "left_knee_pitch": 0.4,
    "left_ankle_pitch": -0.2,
    "left_ankle_roll": 0.0,
    "right_hip_pitch": -0.2,
    "right_hip_roll": 0.0,
    "right_knee_pitch": 0.4,
    "right_ankle_pitch": -0.2,
    "right_ankle_roll": 0.0,
}


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


@dataclass(frozen=True)
class CommandRanges:
    """Trained velocity command bounds ``[min, max]`` for ``(vx, vy, wz)``."""

    lin_vel_x: tuple[float, float] = (-0.2, 0.3)
    lin_vel_y: tuple[float, float] = (-0.15, 0.15)
    ang_vel_z: tuple[float, float] = (-0.35, 0.35)

    def clamp(self, cmd: tuple[float, float, float]) -> tuple[tuple[float, float, float], bool]:
        vx = max(self.lin_vel_x[0], min(self.lin_vel_x[1], float(cmd[0])))
        vy = max(self.lin_vel_y[0], min(self.lin_vel_y[1], float(cmd[1])))
        wz = max(self.ang_vel_z[0], min(self.ang_vel_z[1], float(cmd[2])))
        changed = (
            abs(vx - cmd[0]) > 1e-9 or abs(vy - cmd[1]) > 1e-9 or abs(wz - cmd[2]) > 1e-9
        )
        return (vx, vy, wz), changed


@dataclass(frozen=True)
class PolicyContract:
    """Parsed deployment contract loaded from ``<policy>.json``."""

    task: str
    control_hz: float
    obs_dim: int
    action_dim: int
    obs_normalized_in_graph: bool
    action_scale: float
    joint_names: tuple[str, ...]
    default_joint_pos: tuple[float, ...]
    command_ranges: CommandRanges = field(default_factory=CommandRanges)
    onnx_path: Path | None = None
    metadata_path: Path | None = None
    iteration: int | None = None
    test_zero_obs_action: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.obs_dim != 39:
            raise ValueError(f"Unsupported obs_dim={self.obs_dim}; Argo policy runner expects 39.")
        if self.action_dim != 10:
            raise ValueError(
                f"Unsupported action_dim={self.action_dim}; Argo policy runner expects 10."
            )
        if self.control_hz <= 0.0:
            raise ValueError(f"control_hz must be > 0, got {self.control_hz}")
        if self.action_scale <= 0.0:
            raise ValueError(f"action_scale must be > 0, got {self.action_scale}")
        if set(self.joint_names) != set(USD_JOINT_ORDER) or len(self.joint_names) != 10:
            raise ValueError(
                f"joint_names must be a permutation of the 10 USD joints, got {self.joint_names}"
            )
        if len(self.default_joint_pos) != 10:
            raise ValueError(
                f"default_joint_pos must have 10 entries, got {len(self.default_joint_pos)}"
            )
        if self.test_zero_obs_action is not None and len(self.test_zero_obs_action) != 10:
            raise ValueError(
                f"test_zero_obs_action must have 10 entries, got {len(self.test_zero_obs_action)}"
            )

    @property
    def dt(self) -> float:
        return 1.0 / self.control_hz

    def default_joint_pos_dict(self) -> dict[str, float]:
        return dict(zip(self.joint_names, self.default_joint_pos, strict=True))

    @classmethod
    def default_sim2real_30hz(cls) -> PolicyContract:
        """Built-in fallback contract matching ``argo_sim2real_30hz.json`` (for ``--zero-policy``)."""
        return cls(
            task="ArgoHumanoidRl-Locomotion-Argo-Sim2Real (zero-action hold)",
            control_hz=30.0,
            obs_dim=39,
            action_dim=10,
            obs_normalized_in_graph=True,
            action_scale=0.25,
            joint_names=_DEFAULT_SIM2REAL_JOINT_NAMES,
            default_joint_pos=tuple(_DEFAULT_SIM2REAL_POS[j] for j in _DEFAULT_SIM2REAL_JOINT_NAMES),
            command_ranges=CommandRanges(),
        )

    @classmethod
    def load(cls, path: str | Path) -> PolicyContract:
        """Load a deployment contract from either its ``.json`` metadata or sibling ``.onnx`` path."""
        raw_path = Path(path)
        if raw_path.suffix.lower() == ".onnx":
            onnx_override: Path | None = raw_path
            meta_path = raw_path.with_suffix(".json")
            if not meta_path.exists():
                raise FileNotFoundError(
                    f"Sibling metadata JSON not found for ONNX model {raw_path}: expected {meta_path}"
                )
        else:
            onnx_override = None
            meta_path = raw_path
            if not meta_path.exists():
                raise FileNotFoundError(f"Policy contract JSON not found: {meta_path}")

        data = json.loads(meta_path.read_text(encoding="utf-8"))
        joint_names = tuple(str(j) for j in data["joint_names"])

        if "default_joint_pos_list" in data:
            default_pos = tuple(float(v) for v in data["default_joint_pos_list"])
            if "default_joint_pos" in data:
                by_name = data["default_joint_pos"]
                for name, val in zip(joint_names, default_pos, strict=True):
                    if name in by_name and abs(float(by_name[name]) - val) > 1e-6:
                        raise ValueError(
                            f"Mismatch in default_joint_pos for {name!r}: "
                            f"dict={by_name[name]} vs list={val}"
                        )
        elif "default_joint_pos" in data:
            by_name = data["default_joint_pos"]
            default_pos = tuple(float(by_name[name]) for name in joint_names)
        else:
            raise ValueError(f"Policy contract {meta_path} missing default_joint_pos.")

        hw_limits = data.get("hardware_limits", {})
        cmd_rng = hw_limits.get("command_ranges", {})
        ranges = CommandRanges(
            lin_vel_x=(
                float(cmd_rng.get("lin_vel_x", (-0.2, 0.3))[0]),
                float(cmd_rng.get("lin_vel_x", (-0.2, 0.3))[1]),
            ),
            lin_vel_y=(
                float(cmd_rng.get("lin_vel_y", (-0.15, 0.15))[0]),
                float(cmd_rng.get("lin_vel_y", (-0.15, 0.15))[1]),
            ),
            ang_vel_z=(
                float(cmd_rng.get("ang_vel_z", (-0.35, 0.35))[0]),
                float(cmd_rng.get("ang_vel_z", (-0.35, 0.35))[1]),
            ),
        )

        ver = data.get("verification", {})
        zero_act_raw = ver.get("test_zero_obs_action")
        zero_act = tuple(float(v) for v in zero_act_raw) if zero_act_raw is not None else None

        onnx_path: Path | None = onnx_override
        if onnx_path is None and data.get("onnx_file"):
            cand = Path(data["onnx_file"])
            onnx_path = cand if cand.is_absolute() else (meta_path.parent / cand)

        return cls(
            task=str(data.get("task", meta_path.stem)),
            control_hz=float(data.get("control_hz", 30.0)),
            obs_dim=int(data.get("obs_dim", 39)),
            action_dim=int(data.get("action_dim", 10)),
            obs_normalized_in_graph=bool(data.get("obs_normalized_in_graph", True)),
            action_scale=float(data.get("action_scale", 0.25)),
            joint_names=joint_names,
            default_joint_pos=default_pos,
            command_ranges=ranges,
            onnx_path=onnx_path,
            metadata_path=meta_path,
            iteration=int(data["iteration"]) if data.get("iteration") is not None else None,
            test_zero_obs_action=zero_act,
        )


@runtime_checkable
class PolicyBackend(Protocol):
    """Protocol for standalone policy inference backends."""

    @property
    def name(self) -> str: ...

    def predict(self, obs: Sequence[float]) -> tuple[float, ...]: ...
    def close(self) -> None: ...


class ZeroActionPolicy:
    """Hardware-free fallback policy that outputs 10 zeros (holds ``default_joint_pos``)."""

    def __init__(self, action_dim: int = 10) -> None:
        self._action_dim = int(action_dim)

    @property
    def name(self) -> str:
        return "zero-action (holds default_joint_pos)"

    def predict(self, obs: Sequence[float]) -> tuple[float, ...]:
        if len(obs) != 39:
            raise ValueError(f"Expected 39-D observation, got {len(obs)}")
        return (0.0,) * self._action_dim

    def close(self) -> None:
        return


class OnnxPolicy:
    """Single-threaded CPU ONNX Runtime policy wrapper for low-jitter Jetson deployment."""

    def __init__(self, onnx_path: str | Path, *, expected_obs_dim: int = 39, expected_action_dim: int = 10) -> None:
        self._path = Path(onnx_path)
        if not self._path.exists():
            raise FileNotFoundError(f"ONNX policy file not found: {self._path}")
        try:
            import numpy as np  # type: ignore[import-not-found]
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Running an ONNX policy requires 'numpy' and 'onnxruntime'.\n"
                "Install the optional RL runtime extra with:\n"
                "  uv sync --extra hardware --extra rl\n"
                "Or pass --zero-policy to test the 30 Hz closed-loop pipeline without ONNX."
            ) from exc

        self._np = np
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(self._path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if not inputs or not outputs:
            raise RuntimeError(f"ONNX model {self._path} has missing inputs or outputs.")
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name
        self._obs_dim = int(expected_obs_dim)
        self._action_dim = int(expected_action_dim)

        in_shape = inputs[0].shape
        if len(in_shape) == 2 and isinstance(in_shape[1], int) and in_shape[1] != self._obs_dim:
            raise ValueError(
                f"ONNX input dim mismatch: model expects {in_shape[1]}, contract expects {self._obs_dim}"
            )
        out_shape = outputs[0].shape
        if len(out_shape) == 2 and isinstance(out_shape[1], int) and out_shape[1] != self._action_dim:
            raise ValueError(
                f"ONNX output dim mismatch: model produces {out_shape[1]}, contract expects {self._action_dim}"
            )

    @property
    def name(self) -> str:
        return f"onnxruntime ({self._path.name})"

    def predict(self, obs: Sequence[float]) -> tuple[float, ...]:
        if len(obs) != self._obs_dim:
            raise ValueError(f"Expected {self._obs_dim}-D observation, got {len(obs)}")
        arr = self._np.asarray(obs, dtype=self._np.float32).reshape(1, self._obs_dim)
        out = self._session.run([self._output_name], {self._input_name: arr})[0]
        flat = out.reshape(-1)
        if flat.shape[0] != self._action_dim:
            raise RuntimeError(
                f"ONNX output length {flat.shape[0]} != expected {self._action_dim}"
            )
        return tuple(float(v) for v in flat)

    def close(self) -> None:
        self._session = None


def verify_policy_zero_obs(
    policy: PolicyBackend,
    contract: PolicyContract,
    *,
    atol: float = 1e-4,
) -> float | None:
    """Verify ``policy.predict(zeros(39))`` against ``contract.test_zero_obs_action``.

    Returns ``max_abs_err`` (or ``None`` if the contract does not include a test vector).
    Raises ``RuntimeError`` on non-finite outputs or mismatch exceeding ``atol``.
    """
    if contract.test_zero_obs_action is None:
        return None
    actual = policy.predict((0.0,) * contract.obs_dim)
    if len(actual) != contract.action_dim or not all(math.isfinite(v) for v in actual):
        raise RuntimeError(f"Policy produced invalid output on zero-obs check: {actual}")
    diffs = [abs(a - e) for a, e in zip(actual, contract.test_zero_obs_action, strict=True)]
    max_err = max(diffs)
    if max_err > atol:
        raise RuntimeError(
            f"ONNX zero-obs parity check FAILED (max_abs_err={max_err:.6g} > {atol:.1e}).\n"
            f"  Expected: {[round(x, 6) for x in contract.test_zero_obs_action]}\n"
            f"  Actual  : {[round(x, 6) for x in actual]}"
        )
    return max_err


def build_observation_39(
    obs: PhysicalObservation,
    *,
    contract: PolicyContract,
    cmd: tuple[float, float, float],
    last_action: Sequence[float],
) -> tuple[float, ...]:
    """Assemble the exact 39-D raw policy observation vector matching ``argo_sim2real_30hz.json``."""
    if obs.joint_names != contract.joint_names:
        raise ValueError(
            "Observation joint_names order does not match PolicyContract.joint_names.\n"
            f"  obs     : {obs.joint_names}\n"
            f"  contract: {contract.joint_names}"
        )
    if len(last_action) != contract.action_dim:
        raise ValueError(f"Expected {contract.action_dim} last_action entries, got {len(last_action)}")

    joint_pos_rel = tuple(
        float(q) - q0 for q, q0 in zip(obs.joint_pos_rad, contract.default_joint_pos, strict=True)
    )
    return (
        float(obs.base_ang_vel[0]),
        float(obs.base_ang_vel[1]),
        float(obs.base_ang_vel[2]),
        float(obs.projected_gravity[0]),
        float(obs.projected_gravity[1]),
        float(obs.projected_gravity[2]),
        float(cmd[0]),
        float(cmd[1]),
        float(cmd[2]),
        *joint_pos_rel,
        *(float(v) for v in obs.joint_vel_rad_s),
        *(float(a) for a in last_action),
    )


def compute_ramped_command(
    elapsed_s: float,
    *,
    target_cmd: tuple[float, float, float],
    stand_hold_s: float = 0.0,
    cmd_ramp_s: float = 0.0,
) -> tuple[float, float, float]:
    """Hold ``(0, 0, 0)`` for ``stand_hold_s`` then linearly ramp to ``target_cmd`` over ``cmd_ramp_s``."""
    if elapsed_s < stand_hold_s:
        return (0.0, 0.0, 0.0)
    if cmd_ramp_s <= 0.0:
        return target_cmd
    frac = max(0.0, min(1.0, (elapsed_s - stand_hold_s) / cmd_ramp_s))
    return (target_cmd[0] * frac, target_cmd[1] * frac, target_cmd[2] * frac)


@dataclass(frozen=True)
class PolicyRunnerConfig:
    """Execution parameters for ``run_policy``."""

    target_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
    duration_s: float | None = None
    standup_ms: int = 1500
    settle_s: float = 1.0
    stand_hold_s: float = 1.0
    cmd_ramp_s: float = 1.0
    action_clip: float | None = 4.0
    command_time_ms: int = 0
    tilt_warn_deg: float = 2.5
    allow_out_of_range_cmd: bool = False
    verify_zero_obs: bool = True
    verify_atol: float = 1e-4
    status_hz: float = 2.0
    log_jsonl: Path | None = None

    def __post_init__(self) -> None:
        if self.duration_s is not None and self.duration_s <= 0.0:
            raise ValueError(f"duration_s must be > 0 or None, got {self.duration_s}")
        if self.standup_ms < 0:
            raise ValueError(f"standup_ms must be >= 0, got {self.standup_ms}")
        if self.settle_s < 0.0:
            raise ValueError(f"settle_s must be >= 0, got {self.settle_s}")
        if self.stand_hold_s < 0.0:
            raise ValueError(f"stand_hold_s must be >= 0, got {self.stand_hold_s}")
        if self.cmd_ramp_s < 0.0:
            raise ValueError(f"cmd_ramp_s must be >= 0, got {self.cmd_ramp_s}")
        if self.action_clip is not None and self.action_clip <= 0.0:
            raise ValueError(f"action_clip must be > 0 or None, got {self.action_clip}")
        if self.command_time_ms < 0:
            raise ValueError(f"command_time_ms must be >= 0, got {self.command_time_ms}")


@dataclass(frozen=True)
class PolicyRunSummary:
    """Telemetry and health summary returned by ``run_policy``."""

    executed: bool
    aborted: bool
    safety_tripped: bool
    stop_reason: str
    policy_name: str
    task: str
    control_hz: float
    target_cmd: tuple[float, float, float]
    steps: int
    elapsed_s: float
    achieved_hz: float
    zero_obs_max_err: float | None
    mean_cycle_ms: float
    p50_cycle_ms: float
    p95_cycle_ms: float
    max_cycle_ms: float
    mean_infer_ms: float
    max_infer_ms: float
    overrun_steps: int
    max_tilt_deg: float
    max_abs_action: float
    clamped_steps: int
    slew_limited_steps: int
    servo_read_drops: int
    imu_errors: int
    servo_errors: int
    log_path: str | None = None
    interventions: tuple[tuple[int, float, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _poll_stdin_intervention() -> str | None:
    """Non-blocking check for an operator Enter/label line on an interactive TTY stdin."""
    stdin = sys.stdin
    if stdin is None:
        return None
    try:
        if not stdin.isatty():
            return None
        fd = stdin.fileno()
        ready, _, _ = select.select([fd], [], [], 0.0)
        if not ready:
            return None
        line = stdin.readline()
    except (OSError, ValueError, io.UnsupportedOperation):
        return None
    if not line:
        return None
    return line.strip() or "manual"


def run_policy(
    robot: ArgoRobotInterface,
    contract: PolicyContract,
    policy: PolicyBackend,
    cfg: PolicyRunnerConfig | None = None,
    *,
    execute: bool = False,
    yes: bool = False,
    out: TextIO | None = None,
    input_fn: Callable[[str], str] = input,
    intervention_poller: Callable[[], str | None] | None = None,
) -> PolicyRunSummary:
    """Preview or execute a standalone RL locomotion policy on ``ArgoRobotInterface``."""
    stream = out if out is not None else sys.stdout
    rcfg = cfg or PolicyRunnerConfig()

    if robot.joint_names != contract.joint_names:
        raise ValueError(
            "ArgoRobotInterface must be constructed with joint_names=contract.joint_names.\n"
            f"  interface: {robot.joint_names}\n"
            f"  contract : {contract.joint_names}"
        )

    eff_cmd = rcfg.target_cmd
    if not rcfg.allow_out_of_range_cmd:
        eff_cmd, was_cmd_clamped = contract.command_ranges.clamp(rcfg.target_cmd)
        if was_cmd_clamped:
            print(
                f"Note: clamped velocity command {rcfg.target_cmd} -> {eff_cmd} "
                f"to trained ranges.",
                file=stream,
            )

    zero_err: float | None = None
    if rcfg.verify_zero_obs and not isinstance(policy, ZeroActionPolicy):
        zero_err = verify_policy_zero_obs(policy, contract, atol=rcfg.verify_atol)

    print(
        f"=== Argo RL Policy Runner ({'EXECUTE' if execute else 'DRY RUN'}) ===",
        file=stream,
    )
    print(f"Task           : {contract.task}", file=stream)
    print(f"Policy backend : {policy.name}", file=stream)
    print(
        f"Control rate   : {contract.control_hz:.1f} Hz (dt={contract.dt * 1000.0:.2f} ms, "
        f"servo time_ms={rcfg.command_time_ms})",
        file=stream,
    )
    print(
        f"Action formula : default_joint_pos + {contract.action_scale} * action "
        f"(clip={rcfg.action_clip})",
        file=stream,
    )
    print(
        f"Target cmd     : vx={eff_cmd[0]:+.2f} m/s, vy={eff_cmd[1]:+.2f} m/s, "
        f"wz={eff_cmd[2]:+.2f} rad/s "
        f"(stand_hold={rcfg.stand_hold_s:.1f}s, ramp={rcfg.cmd_ramp_s:.1f}s)",
        file=stream,
    )
    print(
        f"Safety guards  : max_tilt={robot.safety.max_tilt_deg:.1f}°, "
        f"max_step={robot.safety.max_step_rad} rad, "
        f"torque_off_on_exit={robot.safety.disable_torque_on_exit}",
        file=stream,
    )
    if zero_err is not None:
        print(
            f"Zero-obs check : PASS (max_abs_err={zero_err:.2e} <= {rcfg.verify_atol:.1e})",
            file=stream,
        )
    elif isinstance(policy, ZeroActionPolicy):
        print("Zero-obs check : skipped (zero-action hold policy)", file=stream)

    # Read initial live state and preview startup default_joint_pos + one policy step
    obs0 = robot.read_observation(check_safety=False)
    r0, p0, y0 = quat_to_euler_deg(obs0.base_quat_wxyz)
    print(
        f"\nLive IMU       : rpy=({r0:+.1f}, {p0:+.1f}, {y0:+.1f})° "
        f"tilt={obs0.tilt_deg:.2f}° g=({obs0.projected_gravity[0]:+.3f},"
        f"{obs0.projected_gravity[1]:+.3f},{obs0.projected_gravity[2]:+.3f})",
        file=stream,
    )
    if obs0.tilt_deg > rcfg.tilt_warn_deg:
        print(
            f"WARNING: Standing tilt is {obs0.tilt_deg:.2f}° (> {rcfg.tilt_warn_deg:.1f}°). "
            "Policy was not trained with persistent IMU mounting bias; consider running "
            "`argo-setup imu tare --axes xy --basis game_rotation_vector --persist` while level.",
            file=stream,
        )

    if not execute:
        servo_deg, applied_rad, clamped = robot.usd_rad_to_servo_deg(contract.default_joint_pos)
        obs_39 = build_observation_39(
            obs0,
            contract=contract,
            cmd=eff_cmd,
            last_action=(0.0,) * contract.action_dim,
        )
        t_inf0 = time.perf_counter()
        preview_act = policy.predict(obs_39)
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0

        print("\nStartup default_joint_pos & single-step preview (policy joint order):", file=stream)
        print(
            f"  {'USD Joint':<20s} {'Cur(deg)':>9s} {'Def(deg)':>9s} {'Act(raw)':>9s} "
            f"{'Tgt(deg)':>9s}  Note",
            file=stream,
        )
        print("  " + "-" * 66, file=stream)
        for name, cur_r, def_r, act_v in zip(
            contract.joint_names,
            obs0.joint_pos_rad,
            contract.default_joint_pos,
            preview_act,
            strict=True,
        ):
            tgt_r = def_r + contract.action_scale * act_v
            note = "clamped" if name in clamped else ""
            print(
                f"  {name:<20s} {math.degrees(cur_r):+8.2f}° {math.degrees(def_r):+8.2f}° "
                f"{act_v:+9.4f} {math.degrees(tgt_r):+8.2f}°  {note}",
                file=stream,
            )
        print(f"\nPreview inference latency: {infer_ms:.3f} ms", file=stream)
        print("Mapped Hiwonder servo targets for default_joint_pos:", file=stream)
        for j, sdeg in zip(robot.servos.config.joints, servo_deg, strict=True):
            print(f"  ID {j.servo_id:2d} ({j.name:<18s}): {sdeg:6.2f}°", file=stream)
        print(
            "\nDry run only — tether/support the robot and pass --execute to run the policy.",
            file=stream,
        )
        return PolicyRunSummary(
            executed=False,
            aborted=False,
            safety_tripped=False,
            stop_reason="dry_run",
            policy_name=policy.name,
            task=contract.task,
            control_hz=contract.control_hz,
            target_cmd=eff_cmd,
            steps=0,
            elapsed_s=0.0,
            achieved_hz=0.0,
            zero_obs_max_err=zero_err,
            mean_cycle_ms=0.0,
            p50_cycle_ms=0.0,
            p95_cycle_ms=0.0,
            max_cycle_ms=0.0,
            mean_infer_ms=infer_ms,
            max_infer_ms=infer_ms,
            overrun_steps=0,
            max_tilt_deg=obs0.tilt_deg,
            max_abs_action=max(abs(a) for a in preview_act),
            clamped_steps=0,
            slew_limited_steps=0,
            servo_read_drops=0,
            imu_errors=0,
            servo_errors=0,
            log_path=None,
        )

    # ---- Active execution ----
    imu_h0 = robot.imu.health()
    srv_s0 = robot.servos.stats()
    drops0 = robot.servo_read_drops

    aborted = False
    safety_tripped = False
    stop_reason = "completed"
    cycle_ms_list: list[float] = []
    infer_ms_list: list[float] = []
    overrun_steps = 0
    max_tilt_deg = 0.0
    max_abs_action = 0.0
    clamped_steps = 0
    slew_limited_steps = 0
    steps = 0
    elapsed_s = 0.0
    interventions: list[tuple[int, float, str]] = []
    poll_intervention = (
        intervention_poller if intervention_poller is not None else _poll_stdin_intervention
    )

    log_fp: TextIO | None = None
    log_path_str: str | None = None
    if rcfg.log_jsonl is not None:
        rcfg.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        log_fp = rcfg.log_jsonl.open("w", encoding="utf-8")
        log_path_str = str(rcfg.log_jsonl)

    try:
        # 1. Smoothly ramp to default_joint_pos with torque ON
        print(
            f"\nRamping smoothly to default_joint_pos over {rcfg.standup_ms} ms (torque ON)...",
            file=stream,
        )
        robot.move_to_usd_pose(
            contract.default_joint_pos,
            time_ms=rcfg.standup_ms,
            enable_torque=True,
            wait=True,
        )

        # 2. Settle & prime raw dq/dt estimator
        # In interactive mode (yes=False), let the user hold/lower the robot upright
        # before arming the tilt E-stop on Enter; in --yes mode, enforce immediately.
        if rcfg.settle_s > 0.0:
            t_settle_end = time.perf_counter() + rcfg.settle_s
            while time.perf_counter() < t_settle_end:
                obs_s = robot.read_observation(check_safety=yes)
                time.sleep(min(contract.dt, max(0.0, t_settle_end - time.perf_counter())))
        else:
            obs_s = robot.read_observation(check_safety=yes)

        rs, ps, ys = quat_to_euler_deg(obs_s.base_quat_wxyz)
        print(
            f"Settled at default_joint_pos: rpy=({rs:+.1f}, {ps:+.1f}, {ys:+.1f})° "
            f"tilt={obs_s.tilt_deg:.2f}° max|dq/dt|={max(abs(v) for v in obs_s.joint_vel_rad_s):.3f} rad/s",
            file=stream,
        )
        if obs_s.tilt_deg > rcfg.tilt_warn_deg:
            print(
                f"WARNING: Pre-launch tilt is {obs_s.tilt_deg:.2f}° (> {rcfg.tilt_warn_deg:.1f}°).",
                file=stream,
            )

        if not yes:
            input_fn(
                "Robot is holding default_joint_pos. Set robot upright on ground/tether "
                "and press Enter to start policy loop (Ctrl+C to E-stop): "
            )
            # Arm safety immediately on launch and prime fresh dt for step 0
            obs_launch = robot.read_observation(check_safety=True)
            rl, pl, yl = quat_to_euler_deg(obs_launch.base_quat_wxyz)
            print(
                f"Launch IMU    : rpy=({rl:+.1f}, {pl:+.1f}, {yl:+.1f})° "
                f"tilt={obs_launch.tilt_deg:.2f}°",
                file=stream,
            )

        print(
            f"Policy loop ACTIVE at {contract.control_hz:.1f} Hz "
            f"(Press Enter anytime to mark an intervention; Ctrl+C for immediate E-stop & torque OFF)...",
            file=stream,
        )

        # 3. Deterministic fixed-rate closed-loop
        period_s = contract.dt
        budget_ms = period_s * 1000.0
        last_action: tuple[float, ...] = (0.0,) * contract.action_dim
        t_loop_start = time.perf_counter()
        next_tick = t_loop_start
        next_status = t_loop_start
        status_period_s = (1.0 / rcfg.status_hz) if rcfg.status_hz > 0.0 else float("inf")

        while True:
            t_step0 = time.perf_counter()
            loop_t = t_step0 - t_loop_start
            if rcfg.duration_s is not None and loop_t >= rcfg.duration_s:
                break

            obs = robot.read_observation(check_safety=True)
            max_tilt_deg = max(max_tilt_deg, obs.tilt_deg)

            cur_cmd = compute_ramped_command(
                loop_t,
                target_cmd=eff_cmd,
                stand_hold_s=rcfg.stand_hold_s,
                cmd_ramp_s=rcfg.cmd_ramp_s,
            )
            obs_39 = build_observation_39(
                obs,
                contract=contract,
                cmd=cur_cmd,
                last_action=last_action,
            )

            t_inf0 = time.perf_counter()
            raw_action = policy.predict(obs_39)
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0

            if len(raw_action) != contract.action_dim or not all(
                math.isfinite(a) for a in raw_action
            ):
                robot.emergency_stop()
                raise SafetyViolation(
                    f"Policy emitted non-finite or malformed action at step {steps}: {raw_action}"
                )

            if rcfg.action_clip is not None:
                clip = rcfg.action_clip
                eff_action = tuple(max(-clip, min(clip, a)) for a in raw_action)
            else:
                eff_action = raw_action

            step_max_act = max(abs(a) for a in eff_action)
            max_abs_action = max(max_abs_action, step_max_act)

            q_target = tuple(
                q0 + contract.action_scale * a
                for q0, a in zip(contract.default_joint_pos, eff_action, strict=True)
            )
            cmd_summary = robot.send_joint_targets_rad(
                q_target,
                time_ms=rcfg.command_time_ms,
                apply_slew_limit=True,
                check_safety=True,
            )

            last_action = eff_action
            t_step1 = time.perf_counter()
            cycle_ms = (t_step1 - t_step0) * 1000.0

            intervention_label = poll_intervention()
            intervention_t_s: float | None = None
            if intervention_label is not None:
                intervention_t_s = time.perf_counter() - t_loop_start
                interventions.append((steps, round(intervention_t_s, 5), intervention_label))
                print(
                    f"[INTERVENTION #{len(interventions)} @ t={intervention_t_s:5.2f}s | step={steps:4d}] "
                    f"{intervention_label}",
                    file=stream,
                )

            steps += 1
            cycle_ms_list.append(cycle_ms)
            infer_ms_list.append(infer_ms)
            if cycle_ms > budget_ms:
                overrun_steps += 1
            if cmd_summary.clamped_joints:
                clamped_steps += 1
            if cmd_summary.slew_limited_joints:
                slew_limited_steps += 1

            if log_fp is not None:
                rec = {
                    "step": steps - 1,
                    "t_s": round(loop_t, 5),
                    "cmd": [round(x, 4) for x in cur_cmd],
                    "tilt_deg": round(obs.tilt_deg, 3),
                    "imu_age_ms": (
                        round(obs.imu_age_ms, 3) if obs.imu_age_ms is not None else None
                    ),
                    "imu_ts_ns": obs.timestamp_ns,
                    "base_ang_vel": [round(x, 5) for x in obs.base_ang_vel],
                    "projected_gravity": [round(x, 5) for x in obs.projected_gravity],
                    "joint_pos_rad": [round(x, 5) for x in obs.joint_pos_rad],
                    "joint_vel_rad_s": [round(x, 5) for x in obs.joint_vel_rad_s],
                    "servo_fresh": list(obs.servo_fresh),
                    "joint_fresh": list(obs.joint_fresh),
                    "action": [round(x, 5) for x in eff_action],
                    "q_target_rad": [round(x, 5) for x in cmd_summary.applied_rad],
                    "cycle_ms": round(cycle_ms, 3),
                    "infer_ms": round(infer_ms, 3),
                    "clamped": list(cmd_summary.clamped_joints),
                    "slew_limited": list(cmd_summary.slew_limited_joints),
                    "intervention": intervention_label is not None,
                    "intervention_t_s": (
                        round(intervention_t_s, 5) if intervention_t_s is not None else None
                    ),
                    "intervention_label": intervention_label,
                }
                log_fp.write(json.dumps(rec) + "\n")

            if t_step1 >= next_status:
                print(
                    f"[t={loop_t:5.2f}s | step={steps:4d}] "
                    f"cmd=({cur_cmd[0]:+.2f},{cur_cmd[1]:+.2f},{cur_cmd[2]:+.2f}) "
                    f"tilt={obs.tilt_deg:4.1f}° |a|max={step_max_act:4.2f} "
                    f"cycle={cycle_ms:4.1f}ms infer={infer_ms:4.2f}ms",
                    file=stream,
                )
                next_status = t_step1 + status_period_s

            next_tick += period_s
            sleep_s = next_tick - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                next_tick = time.perf_counter()

        elapsed_s = max(1e-9, time.perf_counter() - t_loop_start)
    except KeyboardInterrupt:
        aborted = True
        stop_reason = "keyboard_interrupt"
        elapsed_s = max(0.0, time.perf_counter() - t_loop_start) if steps > 0 else 0.0
        robot.emergency_stop()
        print("\nInterrupted (Ctrl+C) — emergency STOP sent and torque DISABLED.", file=stream)
    except SafetyViolation as exc:
        aborted = True
        safety_tripped = True
        stop_reason = f"safety_violation: {exc}"
        elapsed_s = max(0.0, time.perf_counter() - t_loop_start) if steps > 0 else 0.0
        robot.emergency_stop()
        print(f"\nSAFETY E-STOP: {exc}", file=stream)
    finally:
        if log_fp is not None:
            log_fp.close()

    imu_h1 = robot.imu.health()
    srv_s1 = robot.servos.stats()
    imu_err = (
        (imu_h1.read_errors - imu_h0.read_errors)
        + (imu_h1.write_errors - imu_h0.write_errors)
        + (imu_h1.malformed_headers - imu_h0.malformed_headers)
        + (imu_h1.hub_resets - imu_h0.hub_resets)
    )
    srv_err = (
        (srv_s1.timeouts - srv_s0.timeouts)
        + (srv_s1.checksum_errors - srv_s0.checksum_errors)
        + (srv_s1.io_errors - srv_s0.io_errors)
    )

    sorted_cyc = sorted(cycle_ms_list)
    mean_cyc = (sum(cycle_ms_list) / len(cycle_ms_list)) if cycle_ms_list else 0.0
    mean_inf = (sum(infer_ms_list) / len(infer_ms_list)) if infer_ms_list else 0.0
    max_inf = max(infer_ms_list) if infer_ms_list else 0.0
    achieved_hz = (steps / elapsed_s) if (steps > 0 and elapsed_s > 0.0) else 0.0

    summary = PolicyRunSummary(
        executed=True,
        aborted=aborted,
        safety_tripped=safety_tripped,
        stop_reason=stop_reason,
        policy_name=policy.name,
        task=contract.task,
        control_hz=contract.control_hz,
        target_cmd=eff_cmd,
        steps=steps,
        elapsed_s=elapsed_s,
        achieved_hz=achieved_hz,
        zero_obs_max_err=zero_err,
        mean_cycle_ms=mean_cyc,
        p50_cycle_ms=_percentile(sorted_cyc, 50.0),
        p95_cycle_ms=_percentile(sorted_cyc, 95.0),
        max_cycle_ms=sorted_cyc[-1] if sorted_cyc else 0.0,
        mean_infer_ms=mean_inf,
        max_infer_ms=max_inf,
        overrun_steps=overrun_steps,
        max_tilt_deg=max_tilt_deg,
        max_abs_action=max_abs_action,
        clamped_steps=clamped_steps,
        slew_limited_steps=slew_limited_steps,
        servo_read_drops=robot.servo_read_drops - drops0,
        imu_errors=imu_err,
        servo_errors=srv_err,
        log_path=log_path_str,
        interventions=tuple(interventions),
    )

    print("\n=== Policy Run Summary ===", file=stream)
    print(f"  Stop reason   : {summary.stop_reason}", file=stream)
    print(
        f"  Steps / rate  : {summary.steps} steps in {summary.elapsed_s:.2f}s "
        f"({summary.achieved_hz:.1f} Hz vs {summary.control_hz:.1f} Hz target, "
        f"overruns={summary.overrun_steps})",
        file=stream,
    )
    print(
        f"  Cycle timing  : mean={summary.mean_cycle_ms:.2f} ms, p50={summary.p50_cycle_ms:.2f} ms, "
        f"p95={summary.p95_cycle_ms:.2f} ms, max={summary.max_cycle_ms:.2f} ms "
        f"(infer mean={summary.mean_infer_ms:.2f} ms, max={summary.max_infer_ms:.2f} ms)",
        file=stream,
    )
    print(
        f"  Safety / load : max_tilt={summary.max_tilt_deg:.1f}°, "
        f"max|action|={summary.max_abs_action:.3f}, "
        f"clamped_steps={summary.clamped_steps}, slew_limited_steps={summary.slew_limited_steps}",
        file=stream,
    )
    print(
        f"  Bus health    : imu_errors={summary.imu_errors}, servo_errors={summary.servo_errors}, "
        f"servo_read_drops={summary.servo_read_drops}",
        file=stream,
    )
    if summary.interventions:
        marks = ", ".join(
            f"(step={st}, t={ts:.2f}s, {lbl!r})" for st, ts, lbl in summary.interventions
        )
        print(f"  Interventions : {len(summary.interventions)} [{marks}]", file=stream)
    if summary.log_path:
        print(f"  Episode log   : {summary.log_path}", file=stream)
    return summary
