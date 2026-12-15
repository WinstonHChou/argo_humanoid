"""Dedicated 30 Hz ONNX RL policy runner for Argo V3.2 (41-D observation with gait clock).

This module implements an isolated V3.2 deployment path while leaving the existing
39-D V1/V2 runner (``argo_humanoid.rl.policy``) completely unchanged.

Observation contract (41-D, raw unnormalized — normalized inside the ONNX graph):
- ``[0:3]``   ``base_ang_vel`` (rad/s, torso FLU body frame)
- ``[3:6]``   ``projected_gravity`` (unit vector, ``(0, 0, -1)`` upright)
- ``[6:9]``   ``velocity_commands`` (``[vx, vy, wz]``; ramped command used by gait clock)
- ``[9:19]``  ``joint_pos_rel = q_meas - default_joint_pos`` (metadata ``joint_names`` order)
- ``[19:29]`` ``joint_vel`` (rad/s, raw 30 Hz finite-difference ``dq/dt``; zero on step 0)
- ``[29:39]`` ``last_action`` (previous action clipped to ``[-4, 4]`` before slew/projection; zero on step 0)
- ``[39:41]`` ``gait_phase`` (``[sin(2*pi*k/30), cos(2*pi*k/30)]`` while ``vx > 0``, else ``[0, 0]``)

Action processing (identical to V2):
- Clip raw policy output to ``[-4, +4]``.
- Store clipped action as ``last_action`` before slew limiting and workspace projection.
- ``q_requested = default_joint_pos + 0.25 * clipped_action``.
- Apply per-step slew limit (``±0.35 rad``), direct-drive joint limits, and CAD + EEPROM
  parallel ankle projection via ``ArgoRobotInterface.send_joint_targets_rad(..., time_ms=0)``.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import select
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TextIO

from ..config import RobotConfig
from ..imu import MockImu
from ..math_utils import quat_to_euler_deg
from ..servos import MockServoBus
from .interface import ArgoRobotInterface, SafetyConfig, SafetyViolation
from .policy import CommandRanges, PolicyBackend, _percentile, _poll_stdin_intervention
from .state import USD_JOINT_ORDER, PhysicalObservation

V32Mode = Literal["stand", "walk-profile"]

_EXPECTED_OBS_LAYOUT_V32: tuple[tuple[str, tuple[int, int]], ...] = (
    ("base_ang_vel", (0, 3)),
    ("projected_gravity", (3, 6)),
    ("velocity_commands", (6, 9)),
    ("joint_pos_rel", (9, 19)),
    ("joint_vel", (19, 29)),
    ("last_action", (29, 39)),
    ("gait_phase", (39, 41)),
)


def _finite_or_none(val: float) -> float | None:
    f = float(val)
    return f if math.isfinite(f) else None


@dataclass(frozen=True)
class GaitClockConfig:
    """Metadata parameters for the V3.2 decision-stepped gait clock."""

    period_steps: int = 30
    start_tick: int = 0
    reset_when: str = "vx <= 0"
    initial_hold_steps: int = 60

    def __post_init__(self) -> None:
        if self.period_steps <= 0:
            raise ValueError(f"gait_clock.period_steps must be > 0, got {self.period_steps}")
        if not (0 <= self.start_tick < self.period_steps):
            raise ValueError(
                f"gait_clock.start_tick must be in [0, {self.period_steps}), got {self.start_tick}"
            )
        if self.initial_hold_steps < 0:
            raise ValueError(
                f"gait_clock.initial_hold_steps must be >= 0, got {self.initial_hold_steps}"
            )


@dataclass(frozen=True)
class GaitClockStep:
    """Output of a single decision step of ``GaitClockV32``."""

    tick_used: int
    next_tick: int
    active: bool
    phase: tuple[float, float]


class GaitClockV32:
    """Decision-stepped 30-tick sinusoidal gait clock matching Argo V3.2 training.

    Rules:
    - Initialize ``k = start_tick`` (``0``).
    - If ``vx <= 0``: reset ``k = start_tick`` and emit ``phase = (0.0, 0.0)``.
    - Else: compute ``angle = 2 * pi * k / period_steps``, emit
      ``(sin(angle), cos(angle))``, and advance ``k = (k + 1) % period_steps``.
    - First positive command frame emits ``(0.0, 1.0)`` (``tick_used = 0``).
    - Tick 15 emits ``(0.0, -1.0)``.
    - Continues advancing through positive ramp-down commands.
    """

    def __init__(self, *, period_steps: int = 30, start_tick: int = 0) -> None:
        if period_steps <= 0:
            raise ValueError(f"period_steps must be > 0, got {period_steps}")
        if not (0 <= start_tick < period_steps):
            raise ValueError(f"start_tick must be in [0, {period_steps}), got {start_tick}")
        self._period_steps = int(period_steps)
        self._start_tick = int(start_tick)
        self._k = self._start_tick

    @property
    def period_steps(self) -> int:
        return self._period_steps

    @property
    def next_tick(self) -> int:
        return self._k

    def reset(self) -> None:
        self._k = self._start_tick

    def step(self, vx: float) -> GaitClockStep:
        if float(vx) <= 0.0:
            self._k = self._start_tick
            return GaitClockStep(
                tick_used=0,
                next_tick=self._k,
                active=False,
                phase=(0.0, 0.0),
            )
        tick_used = self._k
        angle = 2.0 * math.pi * float(tick_used) / float(self._period_steps)
        phase = (math.sin(angle), math.cos(angle))
        self._k = (self._k + 1) % self._period_steps
        return GaitClockStep(
            tick_used=tick_used,
            next_tick=self._k,
            active=True,
            phase=phase,
        )


def v32_walk_profile_vx(
    step_idx: int,
    *,
    target_vx: float = 0.20,
    hold_steps: int = 60,
    plateau_steps: int = 30,
) -> float:
    """Exact zero-based V3.2/V3.3B supervised walk command profile for control frame ``i``.

    ``vx = target_vx * max(0, min(i - (hold_steps - 1), (hold_steps + 60 + plateau_steps) - i, 30)) / 30.0``

    - Default ``hold_steps=60, plateau_steps=30`` gives ``max(0, min(i - 59, 150 - i, 30)) / 30.0``.
    - ``hold_steps=180, plateau_steps=30`` (6 s hold, 1 s plateau) gives ``max(0, min(i - 179, 270 - i, 30)) / 30.0``.
    - ``hold_steps=180, plateau_steps=60`` (6 s hold, 2 s extended plateau) gives ``max(0, min(i - 179, 300 - i, 30)) / 30.0``.
    """
    i = int(step_idx)
    if i < 0:
        raise ValueError(f"step_idx must be >= 0, got {step_idx}")
    if hold_steps < 0:
        raise ValueError(f"hold_steps must be >= 0, got {hold_steps}")
    if plateau_steps < 0:
        raise ValueError(f"plateau_steps must be >= 0, got {plateau_steps}")
    stop_step = hold_steps + 60 + plateau_steps
    num = max(0, min(i - (hold_steps - 1), stop_step - i, 30))
    return float(target_vx) * float(num) / 30.0


def v32_command_for_step(
    step_idx: int,
    *,
    mode: V32Mode,
    target_vx: float = 0.0,
    hold_steps: int = 60,
    plateau_steps: int = 30,
) -> tuple[float, float, float]:
    """Return exact ``(vx, vy, wz)`` for zero-based control frame ``step_idx``."""
    if mode == "stand":
        return (0.0, 0.0, 0.0)
    if mode == "walk-profile":
        return (
            v32_walk_profile_vx(
                step_idx,
                target_vx=target_vx,
                hold_steps=hold_steps,
                plateau_steps=plateau_steps,
            ),
            0.0,
            0.0,
        )
    raise ValueError(f"Unsupported V3.2 mode: {mode!r}")


@dataclass(frozen=True)
class PolicyContractV32:
    """Parsed V3.2/V3.3B 41-D deployment contract loaded from policy metadata ``.json``."""

    task: str
    control_hz: float
    obs_dim: int
    action_dim: int
    obs_normalized_in_graph: bool
    action_scale: float
    action_clip: float
    max_step_rad: float
    command_time_ms: int
    joint_names: tuple[str, ...]
    default_joint_pos: tuple[float, ...]
    command_ranges: CommandRanges = field(
        default_factory=lambda: CommandRanges(
            lin_vel_x=(0.0, 0.3),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
        )
    )
    gait_clock: GaitClockConfig = field(default_factory=GaitClockConfig)
    onnx_path: Path | None = None
    parity_npz_path: Path | None = None
    metadata_path: Path | None = None
    iteration: int | None = None
    test_zero_obs_action: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.obs_dim != 41:
            raise ValueError(
                f"Unsupported obs_dim={self.obs_dim}; Argo V3.2 runner requires obs_dim=41."
            )
        if self.action_dim != 10:
            raise ValueError(
                f"Unsupported action_dim={self.action_dim}; Argo V3.2 runner requires action_dim=10."
            )
        if not self.obs_normalized_in_graph:
            raise ValueError(
                "V3.2 contract must have obs_normalized_in_graph=True (normalization embedded in ONNX)."
            )
        if self.control_hz <= 0.0:
            raise ValueError(f"control_hz must be > 0, got {self.control_hz}")
        if self.action_scale <= 0.0:
            raise ValueError(f"action_scale must be > 0, got {self.action_scale}")
        if self.action_clip <= 0.0:
            raise ValueError(f"action_clip must be > 0, got {self.action_clip}")
        if self.max_step_rad <= 0.0:
            raise ValueError(f"max_step_rad must be > 0, got {self.max_step_rad}")
        if self.command_time_ms != 0:
            raise ValueError(
                f"V3.2 contract requires command_time_ms=0, got {self.command_time_ms}"
            )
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
        if self.gait_clock.period_steps != 30:
            raise ValueError(
                f"V3.2 runner expects gait_clock.period_steps=30, got {self.gait_clock.period_steps}"
            )

    @property
    def dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def policy_version(self) -> str:
        """Short version tag derived from ``task`` (e.g. ``'v3.2'`` or ``'v3.3b'``)."""
        task_l = self.task.lower()
        if "v3.3b" in task_l:
            return "v3.3b"
        if "v3.3" in task_l:
            return "v3.3"
        return "v3.2"

    def default_joint_pos_dict(self) -> dict[str, float]:
        return dict(zip(self.joint_names, self.default_joint_pos, strict=True))

    @classmethod
    def load(cls, path: str | Path) -> PolicyContractV32:
        """Load a V3.2 contract from its ``.json`` metadata or sibling ``.onnx`` path."""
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
                raise FileNotFoundError(f"V3.2 policy contract JSON not found: {meta_path}")

        data = json.loads(meta_path.read_text(encoding="utf-8"))

        # Validate explicit obs_layout if present in metadata
        obs_layout = data.get("obs_layout")
        if obs_layout is not None:
            parsed_layout = tuple(
                (str(item["name"]), (int(item["slice"][0]), int(item["slice"][1])))
                for item in obs_layout
            )
            if parsed_layout != _EXPECTED_OBS_LAYOUT_V32:
                raise ValueError(
                    "V3.2 metadata obs_layout does not match the 41-D V3.2 contract.\n"
                    f"  expected: {_EXPECTED_OBS_LAYOUT_V32}\n"
                    f"  actual  : {parsed_layout}"
                )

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
                float(cmd_rng.get("lin_vel_x", (0.0, 0.3))[0]),
                float(cmd_rng.get("lin_vel_x", (0.0, 0.3))[1]),
            ),
            lin_vel_y=(
                float(cmd_rng.get("lin_vel_y", (0.0, 0.0))[0]),
                float(cmd_rng.get("lin_vel_y", (0.0, 0.0))[1]),
            ),
            ang_vel_z=(
                float(cmd_rng.get("ang_vel_z", (0.0, 0.0))[0]),
                float(cmd_rng.get("ang_vel_z", (0.0, 0.0))[1]),
            ),
        )

        gc_raw = data.get("gait_clock")
        if not isinstance(gc_raw, dict):
            raise ValueError(
                f"Policy contract {meta_path} missing required 'gait_clock' section for V3.2."
            )
        gait_clock = GaitClockConfig(
            period_steps=int(gc_raw.get("period_steps", 30)),
            start_tick=int(gc_raw.get("start_tick", 0)),
            reset_when=str(gc_raw.get("reset_when", "vx <= 0")),
            initial_hold_steps=int(gc_raw.get("initial_hold_steps", 60)),
        )

        ver = data.get("verification", {})
        zero_act_raw = ver.get("test_zero_obs_action")
        zero_act = tuple(float(v) for v in zero_act_raw) if zero_act_raw is not None else None

        onnx_path: Path | None = onnx_override
        if onnx_path is None and data.get("onnx_file"):
            cand = Path(data["onnx_file"])
            onnx_path = cand if cand.is_absolute() else (meta_path.parent / cand)

        parity_cand = meta_path.with_suffix(".parity.npz")
        parity_npz_path = parity_cand if parity_cand.exists() else None

        return cls(
            task=str(data.get("task", meta_path.stem)),
            control_hz=float(data.get("control_hz", 30.0)),
            obs_dim=int(data["obs_dim"]),
            action_dim=int(data["action_dim"]),
            obs_normalized_in_graph=bool(data.get("obs_normalized_in_graph", False)),
            action_scale=float(data.get("action_scale", 0.25)),
            action_clip=float(data.get("action_clip", 4.0)),
            max_step_rad=float(hw_limits.get("max_step_rad", 0.35)),
            command_time_ms=int(hw_limits.get("command_time_ms", 0)),
            joint_names=joint_names,
            default_joint_pos=default_pos,
            command_ranges=ranges,
            gait_clock=gait_clock,
            onnx_path=onnx_path,
            parity_npz_path=parity_npz_path,
            metadata_path=meta_path,
            iteration=int(data["iteration"]) if data.get("iteration") is not None else None,
            test_zero_obs_action=zero_act,
        )


class OnnxPolicyV32:
    """Single-threaded CPU ONNX Runtime wrapper dedicated to 41-D V3.2 policies."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        expected_obs_dim: int = 41,
        expected_action_dim: int = 10,
    ) -> None:
        self._path = Path(onnx_path)
        if not self._path.exists():
            raise FileNotFoundError(f"V3.2 ONNX policy file not found: {self._path}")
        try:
            import numpy as np  # type: ignore[import-not-found]
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Running the V3.2 ONNX policy requires 'numpy' and 'onnxruntime'.\n"
                "Install the optional RL runtime extra with:\n"
                "  uv sync --extra hardware --extra rl"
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
        self._providers = tuple(self._session.get_providers())
        if "CPUExecutionProvider" not in self._providers:
            raise RuntimeError(
                f"Expected CPUExecutionProvider for deterministic Jetson inference, got {self._providers}"
            )

        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if not inputs or not outputs:
            raise RuntimeError(f"ONNX model {self._path} has missing inputs or outputs.")

        in0 = inputs[0]
        out0 = outputs[0]
        self._input_name = in0.name
        self._output_name = out0.name
        self._input_type = str(in0.type)
        self._output_type = str(out0.type)
        self._input_shape = tuple(in0.shape)
        self._output_shape = tuple(out0.shape)
        self._obs_dim = int(expected_obs_dim)
        self._action_dim = int(expected_action_dim)

        if self._input_type != "tensor(float)":
            raise ValueError(
                f"V3.2 ONNX input must be float32 ('tensor(float)'), got {self._input_type!r}"
            )
        if self._output_type != "tensor(float)":
            raise ValueError(
                f"V3.2 ONNX output must be float32 ('tensor(float)'), got {self._output_type!r}"
            )
        if (
            len(self._input_shape) != 2
            or not isinstance(self._input_shape[1], int)
            or self._input_shape[1] != self._obs_dim
        ):
            raise ValueError(
                f"V3.2 ONNX input shape mismatch: model has {self._input_shape}, "
                f"expected [batch, {self._obs_dim}]"
            )
        if (
            len(self._output_shape) != 2
            or not isinstance(self._output_shape[1], int)
            or self._output_shape[1] != self._action_dim
        ):
            raise ValueError(
                f"V3.2 ONNX output shape mismatch: model has {self._output_shape}, "
                f"expected [batch, {self._action_dim}]"
            )

    @property
    def name(self) -> str:
        return f"onnxruntime-v32 ({self._path.name})"

    @property
    def providers(self) -> tuple[str, ...]:
        return self._providers

    @property
    def input_name(self) -> str:
        return self._input_name

    @property
    def output_name(self) -> str:
        return self._output_name

    @property
    def input_type(self) -> str:
        return self._input_type

    @property
    def output_type(self) -> str:
        return self._output_type

    @property
    def input_shape(self) -> tuple[Any, ...]:
        return self._input_shape

    @property
    def output_shape(self) -> tuple[Any, ...]:
        return self._output_shape

    def predict(self, obs: Sequence[float]) -> tuple[float, ...]:
        if len(obs) != self._obs_dim:
            raise ValueError(f"Expected {self._obs_dim}-D observation, got {len(obs)}")
        arr = self._np.asarray(obs, dtype=self._np.float32).reshape(1, self._obs_dim)
        out = self._session.run([self._output_name], {self._input_name: arr})[0]
        if out.dtype != self._np.float32:
            raise RuntimeError(f"Expected float32 ONNX output, got {out.dtype}")
        flat = out.reshape(-1)
        if flat.shape[0] != self._action_dim:
            raise RuntimeError(
                f"ONNX output length {flat.shape[0]} != expected {self._action_dim}"
            )
        return tuple(float(v) for v in flat)

    def close(self) -> None:
        self._session = None


def build_observation_41(
    obs: PhysicalObservation,
    *,
    contract: PolicyContractV32,
    cmd: tuple[float, float, float],
    last_action: Sequence[float],
    gait_phase: tuple[float, float],
) -> tuple[float, ...]:
    """Assemble the exact 41-D raw V3.2 policy observation vector."""
    if obs.joint_names != contract.joint_names:
        raise ValueError(
            "Observation joint_names order does not match PolicyContractV32.joint_names.\n"
            f"  obs     : {obs.joint_names}\n"
            f"  contract: {contract.joint_names}"
        )
    if len(last_action) != contract.action_dim:
        raise ValueError(
            f"Expected {contract.action_dim} last_action entries, got {len(last_action)}"
        )
    if len(gait_phase) != 2:
        raise ValueError(f"Expected 2 gait_phase entries (sin, cos), got {len(gait_phase)}")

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
        float(gait_phase[0]),
        float(gait_phase[1]),
    )


def verify_sha256sums(directory: Path) -> tuple[bool, int]:
    """Verify ``SHA256SUMS`` if present in ``directory``.

    Returns ``(checked, file_count)``. Raises ``RuntimeError`` on checksum mismatch
    or missing listed file.
    """
    sums_path = directory / "SHA256SUMS"
    if not sums_path.exists():
        return (False, 0)
    checked_count = 0
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise RuntimeError(f"Malformed line in {sums_path}: {raw_line!r}")
        expected_hex, rel_name = parts[0].lower(), parts[1].lstrip("*").strip()
        target = directory / rel_name
        if not target.exists():
            raise RuntimeError(f"SHA256SUMS lists missing file: {target}")
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest().lower()
        if actual_hex != expected_hex:
            raise RuntimeError(
                f"SHA256 mismatch for {target}: expected {expected_hex}, got {actual_hex}"
            )
        checked_count += 1
    return (True, checked_count)


@dataclass(frozen=True)
class ParityVerificationReport:
    """Result of full V3.2 offline parity, gait clock, and latency verification."""

    sha256_checked: bool
    sha256_files: int
    providers: tuple[str, ...]
    zero_obs_max_abs_err: float | None
    parity_samples: int
    parity_max_abs_err: float
    parity_mean_abs_err: float
    phase_max_abs_err: float
    walk_cmd_max_abs_err: float
    last_action_max_abs_err: float
    mean_infer_ms: float
    p50_infer_ms: float
    p95_infer_ms: float
    max_infer_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_policy_v32(
    policy: PolicyBackend,
    contract: PolicyContractV32,
    *,
    parity_npz_path: str | Path | None = None,
    atol: float = 1e-4,
    rtol: float = 1e-5,
    require_parity_npz: bool = True,
) -> ParityVerificationReport:
    """Verify V3.2 policy numerical parity, gait clock, command schedule, and latency.

    Checks:
    1. ``SHA256SUMS`` if present alongside the contract metadata.
    2. Zero-observation vector against ``contract.test_zero_obs_action``.
    3. All 630 rows of ``argo_sim2real_v32_30hz.parity.npz`` via batch-1 inference.
    4. Independent gait clock phase generation on each of the 3 interleaved sequences
       (stand, 0.20 m/s, 0.25 m/s).
    5. Exact ``v32_walk_profile_vx`` schedule against the 0.20 and 0.25 sequences.
    6. ``last_action`` chaining (clipped to ``±action_clip``) across all 3 sequences.
    """
    import numpy as np  # type: ignore[import-not-found]

    sha_checked = False
    sha_files = 0
    if contract.metadata_path is not None:
        sha_checked, sha_files = verify_sha256sums(contract.metadata_path.parent)

    providers = policy.providers if isinstance(policy, OnnxPolicyV32) else ()

    # 1. Zero-obs check
    zero_err: float | None = None
    if contract.test_zero_obs_action is not None:
        actual0 = policy.predict((0.0,) * contract.obs_dim)
        if len(actual0) != contract.action_dim or not all(math.isfinite(v) for v in actual0):
            raise RuntimeError(f"V3.2 zero-obs output invalid: {actual0}")
        zero_err = max(
            abs(a - e) for a, e in zip(actual0, contract.test_zero_obs_action, strict=True)
        )
        if zero_err > atol:
            raise RuntimeError(
                f"V3.2 zero-obs parity check FAILED (max_abs_err={zero_err:.6g} > {atol:.1e}).\n"
                f"  Expected: {[round(x, 6) for x in contract.test_zero_obs_action]}\n"
                f"  Actual  : {[round(x, 6) for x in actual0]}"
            )

    npz_path = Path(parity_npz_path) if parity_npz_path is not None else contract.parity_npz_path
    if npz_path is None or not npz_path.exists():
        if require_parity_npz:
            raise FileNotFoundError(
                f"V3.2 parity NPZ file not found (expected {npz_path}). "
                "Pass --parity-npz <path-to-argo_sim2real_v32_30hz.parity.npz>."
            )
        return ParityVerificationReport(
            sha256_checked=sha_checked,
            sha256_files=sha_files,
            providers=providers,
            zero_obs_max_abs_err=zero_err,
            parity_samples=0,
            parity_max_abs_err=0.0,
            parity_mean_abs_err=0.0,
            phase_max_abs_err=0.0,
            walk_cmd_max_abs_err=0.0,
            last_action_max_abs_err=0.0,
            mean_infer_ms=0.0,
            p50_infer_ms=0.0,
            p95_infer_ms=0.0,
            max_infer_ms=0.0,
        )

    with np.load(npz_path) as data:
        if "obs" not in data or "actions" not in data:
            raise RuntimeError(
                f"Parity NPZ {npz_path} must contain 'obs' and 'actions' arrays, got {list(data.keys())}"
            )
        obs_arr = data["obs"]
        ref_arr = data["actions"]

    if obs_arr.ndim != 2 or obs_arr.shape[1] != contract.obs_dim:
        raise RuntimeError(
            f"Parity NPZ obs shape {obs_arr.shape} does not match expected (N, {contract.obs_dim})"
        )
    if ref_arr.ndim != 2 or ref_arr.shape != (obs_arr.shape[0], contract.action_dim):
        raise RuntimeError(
            f"Parity NPZ actions shape {ref_arr.shape} does not match expected "
            f"({obs_arr.shape[0]}, {contract.action_dim})"
        )
    if obs_arr.dtype != np.float32 or ref_arr.dtype != np.float32:
        raise RuntimeError(
            f"Parity NPZ must be float32, got obs={obs_arr.dtype}, actions={ref_arr.dtype}"
        )

    n_samples = int(obs_arr.shape[0])
    preds = np.empty_like(ref_arr, dtype=np.float32)
    lat_ms: list[float] = []
    for idx in range(n_samples):
        t0 = time.perf_counter()
        out_t = policy.predict(obs_arr[idx])
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        preds[idx, :] = out_t

    abs_diff = np.abs(preds - ref_arr)
    max_abs_err = float(np.max(abs_diff))
    mean_abs_err = float(np.mean(abs_diff))
    ver_label = contract.policy_version.upper()
    if not np.allclose(preds, ref_arr, atol=atol, rtol=rtol):
        worst_idx = int(np.argmax(np.max(abs_diff, axis=1)))
        raise RuntimeError(
            f"{ver_label} {n_samples}-sample parity check FAILED on {npz_path} "
            f"(max_abs_err={max_abs_err:.6e}, atol={atol:.1e}, rtol={rtol:.1e}, worst_row={worst_idx})."
        )

    # Verify interleaved 3-sequence structure when divisible by 3:
    # - 630 rows (3 x 210, V3.2): stand, 0.20 (hold=60, plateau=30), 0.25 (hold=60, plateau=30)
    # - 2160 rows (3 x 720, V3.3B): stand, 0.20 (hold=180, plateau=30), 0.20 (hold=180, plateau=60)
    phase_max_err = 0.0
    walk_cmd_max_err = 0.0
    last_act_max_err = 0.0
    if n_samples >= 3 and n_samples % 3 == 0:
        sub_len = n_samples // 3
        if sub_len == 720:
            seq_specs: tuple[tuple[float, int, int], ...] = (
                (0.0, 0, 0),
                (0.20, 180, 30),
                (0.20, 180, 60),
            )
        else:
            seq_specs = (
                (0.0, 0, 0),
                (0.20, 60, 30),
                (0.25, 60, 30),
            )
        clip = contract.action_clip
        for seq_idx, (tgt_vx, hold_s, plat_s) in enumerate(seq_specs):
            sub_obs = obs_arr[seq_idx::3]
            sub_act = ref_arr[seq_idx::3]
            clock = GaitClockV32(
                period_steps=contract.gait_clock.period_steps,
                start_tick=contract.gait_clock.start_tick,
            )
            for frame_i in range(sub_obs.shape[0]):
                vx = float(sub_obs[frame_i, 6])
                expected_vx = (
                    0.0
                    if tgt_vx == 0.0
                    else v32_walk_profile_vx(
                        frame_i,
                        target_vx=tgt_vx,
                        hold_steps=hold_s,
                        plateau_steps=plat_s,
                    )
                )
                walk_cmd_max_err = max(walk_cmd_max_err, abs(vx - expected_vx))

                p_step = clock.step(vx)
                phase_max_err = max(
                    phase_max_err,
                    abs(p_step.phase[0] - float(sub_obs[frame_i, 39])),
                    abs(p_step.phase[1] - float(sub_obs[frame_i, 40])),
                )

                if frame_i == 0:
                    last_act_max_err = max(
                        last_act_max_err,
                        float(np.max(np.abs(sub_obs[0, 29:39]))),
                    )
                else:
                    prev_clipped = np.clip(sub_act[frame_i - 1], -clip, clip)
                    last_act_max_err = max(
                        last_act_max_err,
                        float(np.max(np.abs(sub_obs[frame_i, 29:39] - prev_clipped))),
                    )

        if phase_max_err > 1e-5:
            raise RuntimeError(
                f"Gait clock phase parity FAILED against {npz_path}: max_err={phase_max_err:.6e}"
            )
        if walk_cmd_max_err > 1e-5:
            raise RuntimeError(
                f"Walk command profile parity FAILED against {npz_path}: max_err={walk_cmd_max_err:.6e}"
            )
        if last_act_max_err > 1e-5:
            raise RuntimeError(
                f"last_action history parity FAILED against {npz_path}: max_err={last_act_max_err:.6e}"
            )

    measured_lat = sorted(lat_ms[10:] if len(lat_ms) > 20 else lat_ms)
    return ParityVerificationReport(
        sha256_checked=sha_checked,
        sha256_files=sha_files,
        providers=providers,
        zero_obs_max_abs_err=zero_err,
        parity_samples=n_samples,
        parity_max_abs_err=max_abs_err,
        parity_mean_abs_err=mean_abs_err,
        phase_max_abs_err=phase_max_err,
        walk_cmd_max_abs_err=walk_cmd_max_err,
        last_action_max_abs_err=last_act_max_err,
        mean_infer_ms=sum(measured_lat) / len(measured_lat),
        p50_infer_ms=_percentile(measured_lat, 50.0),
        p95_infer_ms=_percentile(measured_lat, 95.0),
        max_infer_ms=measured_lat[-1],
    )


def verify_offline_runner_v32(
    robot_cfg: RobotConfig,
    contract: PolicyContractV32,
    policy: PolicyBackend,
    *,
    parity_npz_path: str | Path | None = None,
    out: TextIO | None = None,
) -> ParityVerificationReport:
    """Run the complete motor-disabled V3.2/V3.3B offline verification gate.

    Verifies:
    - SHA256SUMS, metadata contract, ONNX provider/dtype/shape, zero-obs, and all parity NPZ rows
    - Gait clock phase generation (first positive=(0,1), tick 15=(0,-1), ramp-down, reset)
    - Observation ordering, servo mapping, default neutral pose round-trip (zero clamping),
      and V2-equivalent action clipping / slew limiting / parallel ankle projection on a mock interface
    """
    stream = out if out is not None else sys.stdout
    report = verify_policy_v32(
        policy,
        contract,
        parity_npz_path=parity_npz_path,
        require_parity_npz=True,
    )

    # Verify runner observation ordering, default pose mapping, and action pipeline offline
    with ArgoRobotInterface(
        robot_cfg,
        imu=MockImu(robot_cfg.imu, step_sleep=False),
        servos=MockServoBus(robot_cfg.servos, torque_enabled=False),
        joint_names=contract.joint_names,
        safety=SafetyConfig(
            max_tilt_deg=35.0,
            max_step_rad=contract.max_step_rad,
            disable_torque_on_exit=False,
        ),
        vel_filter_alpha=1.0,
        use_imu_thread=False,
    ) as mock_robot:
        servo_deg, applied_rad, clamped = mock_robot.usd_rad_to_servo_deg(
            contract.default_joint_pos
        )
        if clamped:
            raise RuntimeError(
                f"default_joint_pos was clamped by hardware/USD limits: {clamped}"
            )
        roundtrip_rad = mock_robot.servo_deg_to_usd_rad(servo_deg)
        rt_err_deg = max(
            abs(math.degrees(a - b))
            for a, b in zip(roundtrip_rad, contract.default_joint_pos, strict=True)
        )
        if rt_err_deg > 0.25:
            raise RuntimeError(
                f"default_joint_pos IK->FK round-trip error too large: {rt_err_deg:.3f}°"
            )

        # Verify step 0 zero velocity and exact 41-D observation layout
        mock_robot.move_to_usd_pose(contract.default_joint_pos, time_ms=0, wait=False)
        mock_robot.reset_velocity_estimator()
        obs0 = mock_robot.read_observation(check_safety=True)
        if any(abs(v) > 1e-12 for v in obs0.joint_vel_rad_s):
            raise RuntimeError(
                f"Expected exact zero joint velocity on step 0, got {obs0.joint_vel_rad_s}"
            )
        clk = GaitClockV32(
            period_steps=contract.gait_clock.period_steps,
            start_tick=contract.gait_clock.start_tick,
        )
        p0 = clk.step(0.0)
        if p0.phase != (0.0, 0.0) or p0.active:
            raise RuntimeError(f"Expected inactive (0,0) phase at vx=0, got {p0}")
        p1 = clk.step(0.006667)
        if abs(p1.phase[0]) > 1e-9 or abs(p1.phase[1] - 1.0) > 1e-9 or p1.tick_used != 0:
            raise RuntimeError(f"Expected first positive phase (0,1) at tick 0, got {p1}")
        for _ in range(14):
            clk.step(0.1)
        p15 = clk.step(0.1)
        if abs(p15.phase[0]) > 1e-9 or abs(p15.phase[1] + 1.0) > 1e-9 or p15.tick_used != 15:
            raise RuntimeError(f"Expected tick 15 phase (0,-1), got {p15}")

        vec41 = build_observation_41(
            obs0,
            contract=contract,
            cmd=(0.0, 0.0, 0.0),
            last_action=(0.0,) * 10,
            gait_phase=(0.0, 0.0),
        )
        if len(vec41) != 41:
            raise RuntimeError(f"Expected 41-D observation, got {len(vec41)}")
        raw_act = policy.predict(vec41)
        clip = contract.action_clip
        clipped_act = tuple(max(-clip, min(clip, a)) for a in raw_act)
        q_req = tuple(
            q0 + contract.action_scale * a
            for q0, a in zip(contract.default_joint_pos, clipped_act, strict=True)
        )
        cmd_sum = mock_robot.send_joint_targets_rad(
            q_req,
            time_ms=contract.command_time_ms,
            apply_slew_limit=True,
            check_safety=True,
        )

    ver_label = contract.policy_version.upper()
    print(f"=== Argo {ver_label} Offline Verification Gate: PASS ===", file=stream)
    print(f"Task                 : {contract.task} (iter {contract.iteration})", file=stream)
    print(f"Policy               : {policy.name}", file=stream)
    if report.providers:
        print(f"ORT providers        : {list(report.providers)}", file=stream)
    print(
        f"SHA256SUMS           : {'PASS (' + str(report.sha256_files) + ' files)' if report.sha256_checked else 'not present in metadata dir'}",
        file=stream,
    )
    if report.zero_obs_max_abs_err is not None:
        print(f"Zero-obs parity      : PASS (max_abs_err={report.zero_obs_max_abs_err:.3e})", file=stream)
    print(
        f"{report.parity_samples}-sample NPZ parity: PASS ({report.parity_samples} rows, "
        f"max_abs_err={report.parity_max_abs_err:.3e}, mean={report.parity_mean_abs_err:.3e})",
        file=stream,
    )
    print(
        f"Gait clock parity    : PASS (max_phase_err={report.phase_max_abs_err:.3e}, "
        f"max_cmd_err={report.walk_cmd_max_abs_err:.3e}, "
        f"max_last_act_err={report.last_action_max_abs_err:.3e})",
        file=stream,
    )
    print(
        f"Batch-1 ORT latency  : mean={report.mean_infer_ms:.3f} ms, "
        f"p50={report.p50_infer_ms:.3f} ms, p95={report.p95_infer_ms:.3f} ms, "
        f"max={report.max_infer_ms:.3f} ms",
        file=stream,
    )
    print(
        f"Default pose IK/FK   : PASS (clamped=0, max_roundtrip_err={rt_err_deg:.4f}°, "
        f"step0_clamped={list(cmd_sum.clamped_joints)}, step0_slew={list(cmd_sum.slew_limited_joints)})",
        file=stream,
    )
    print("Default pose servo mapping (bus order):", file=stream)
    for j, sdeg in zip(robot_cfg.servos.joints, servo_deg, strict=True):
        print(f"  ID {j.servo_id:2d} ({j.name:<18s}): {sdeg:6.2f}° (limits [{j.min_deg:.1f}°, {j.max_deg:.1f}°])", file=stream)

    return report


@dataclass(frozen=True)
class PolicyRunnerV32Config:
    """Execution parameters for ``run_policy_v32``."""

    mode: V32Mode = "stand"
    target_vx: float = 0.0
    total_steps: int = 600
    walk_hold_steps: int = 60
    walk_plateau_steps: int = 30
    standup_ms: int = 1500
    settle_s: float = 1.0
    action_clip: float = 4.0
    command_time_ms: int = 0
    tilt_warn_deg: float = 2.5
    max_launch_tilt_deg: float | None = None
    allow_above_020: bool = False
    verify_parity: bool = True
    parity_npz_path: Path | None = None
    verify_atol: float = 1e-4
    verify_rtol: float = 1e-5
    status_hz: float = 2.0
    log_jsonl: Path | None = None
    overwrite_log: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("stand", "walk-profile"):
            raise ValueError(f"Unsupported V3.2 mode {self.mode!r}; expected 'stand' or 'walk-profile'.")
        if self.mode == "stand" and abs(self.target_vx) > 1e-9:
            raise ValueError(f"mode='stand' requires target_vx=0.0, got {self.target_vx}")
        if self.mode == "walk-profile":
            if self.target_vx <= 0.0:
                raise ValueError(
                    f"mode='walk-profile' requires target_vx > 0, got {self.target_vx}"
                )
            if self.target_vx > 0.20 + 1e-9 and not self.allow_above_020:
                raise ValueError(
                    f"Refusing target_vx={self.target_vx:.2f} m/s (> 0.20 m/s) before 0.20 m/s review. "
                    "Pass allow_above_020=True / --allow-above-020 only after reviewing 0.20 m/s logs."
                )
        if self.total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {self.total_steps}")
        if self.walk_hold_steps < 0:
            raise ValueError(f"walk_hold_steps must be >= 0, got {self.walk_hold_steps}")
        if self.walk_plateau_steps < 0:
            raise ValueError(f"walk_plateau_steps must be >= 0, got {self.walk_plateau_steps}")
        if self.standup_ms < 0:
            raise ValueError(f"standup_ms must be >= 0, got {self.standup_ms}")
        if self.settle_s < 0.0:
            raise ValueError(f"settle_s must be >= 0, got {self.settle_s}")
        if self.action_clip <= 0.0:
            raise ValueError(f"action_clip must be > 0, got {self.action_clip}")
        if self.command_time_ms != 0:
            raise ValueError(f"V3.2 requires command_time_ms=0, got {self.command_time_ms}")
        if self.max_launch_tilt_deg is not None and self.max_launch_tilt_deg <= 0.0:
            raise ValueError(
                f"max_launch_tilt_deg must be > 0 or None, got {self.max_launch_tilt_deg}"
            )


@dataclass(frozen=True)
class PolicyRunV32Summary:
    """Telemetry and health summary returned by ``run_policy_v32``."""

    executed: bool
    aborted: bool
    safety_tripped: bool
    stop_reason: str
    policy_name: str
    task: str
    mode: V32Mode
    target_vx: float
    control_hz: float
    planned_steps: int
    steps: int
    elapsed_s: float
    achieved_hz: float
    parity_report: ParityVerificationReport | None
    mean_cycle_ms: float
    p50_cycle_ms: float
    p95_cycle_ms: float
    max_cycle_ms: float
    mean_infer_ms: float
    max_infer_ms: float
    overrun_steps: int
    max_tilt_deg: float
    max_abs_raw_action: float
    max_abs_clipped_action: float
    action_clipped_steps: int
    clamped_steps: int
    slew_limited_steps: int
    any_limited_steps: int
    servo_read_drops: int
    imu_errors: int
    servo_errors: int
    log_path: str | None = None
    interventions: tuple[tuple[int, float, str], ...] = ()
    imu_gyro_sample_count: int = 0
    servo_read_drops_by_id: dict[str, int] = field(default_factory=dict)
    max_drops_in_step: int = 0
    correlated_drop_steps_ge3: int = 0
    severe_overrun_steps_gt50ms: int = 0
    servo_timeouts: int = 0
    servo_checksum_errors: int = 0
    servo_io_errors: int = 0
    servo_echo_drops: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _stdin_supports_live_select() -> bool:
    try:
        if not sys.stdin.isatty():
            return False
        sys.stdin.fileno()
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        return False
    return True


def _wait_for_launch_confirmation(
    robot: ArgoRobotInterface,
    *,
    max_launch_tilt_deg: float | None,
    tilt_warn_deg: float,
    stream: TextIO,
    input_fn: Callable[[str], str],
    policy_label: str = "V3.2",
) -> PhysicalObservation:
    """Wait for operator Enter while optionally displaying live IMU tilt and enforcing launch tilt."""
    use_live_tty = input_fn is input and _stdin_supports_live_select()
    limit_note = (
        f" (required tilt <= {max_launch_tilt_deg:.2f}°)"
        if max_launch_tilt_deg is not None
        else f" (recommended tilt <= {tilt_warn_deg:.1f}°)"
    )
    prompt = (
        "Robot is holding default_joint_pos. Set robot upright on level floor with "
        f"overhead fall protection{limit_note} and press Enter to start {policy_label} loop (Ctrl+C to E-stop): "
    )

    while True:
        if use_live_tty:
            print(prompt, file=stream)
            stream.flush()
            while True:
                obs_live = robot.read_observation(check_safety=False)
                rl, pl, yl = quat_to_euler_deg(obs_live.base_quat_wxyz)
                if max_launch_tilt_deg is not None:
                    tag = (
                        f"OK <= {max_launch_tilt_deg:.1f}°"
                        if obs_live.tilt_deg <= max_launch_tilt_deg
                        else f"HIGH > {max_launch_tilt_deg:.1f}°"
                    )
                else:
                    tag = (
                        f"OK <= {tilt_warn_deg:.1f}°"
                        if obs_live.tilt_deg <= tilt_warn_deg
                        else f"WARN > {tilt_warn_deg:.1f}°"
                    )
                stream.write(
                    f"\r  Live IMU: rpy=({rl:+5.1f}, {pl:+5.1f}, {yl:+5.1f})° "
                    f"tilt={obs_live.tilt_deg:5.2f}° [{tag}] — press Enter to launch   "
                )
                stream.flush()
                ready, _, _ = select.select([sys.stdin], [], [], 0.2)
                if ready:
                    sys.stdin.readline()
                    stream.write("\n")
                    stream.flush()
                    break
        else:
            input_fn(prompt)

        obs_launch = robot.read_observation(check_safety=True)
        rl, pl, yl = quat_to_euler_deg(obs_launch.base_quat_wxyz)
        print(
            f"Launch IMU    : rpy=({rl:+.1f}, {pl:+.1f}, {yl:+.1f})° "
            f"tilt={obs_launch.tilt_deg:.2f}°",
            file=stream,
        )
        if max_launch_tilt_deg is not None and obs_launch.tilt_deg > max_launch_tilt_deg:
            print(
                f"LAUNCH BLOCKED: tilt={obs_launch.tilt_deg:.2f}° exceeds "
                f"--max-launch-tilt-deg={max_launch_tilt_deg:.2f}°. "
                "Re-level Argo and press Enter again (Ctrl+C to E-stop).",
                file=stream,
            )
            continue
        return obs_launch


def run_policy_v32(
    robot: ArgoRobotInterface,
    contract: PolicyContractV32,
    policy: PolicyBackend,
    cfg: PolicyRunnerV32Config | None = None,
    *,
    execute: bool = False,
    yes: bool = False,
    out: TextIO | None = None,
    input_fn: Callable[[str], str] = input,
    intervention_poller: Callable[[], str | None] | None = None,
) -> PolicyRunV32Summary:
    """Preview or execute the dedicated V3.2/V3.3B 41-D policy on ``ArgoRobotInterface``."""
    stream = out if out is not None else sys.stdout
    rcfg = cfg or PolicyRunnerV32Config()
    ver_tag = contract.policy_version
    ver_label = ver_tag.upper()

    if robot.joint_names != contract.joint_names:
        raise ValueError(
            "ArgoRobotInterface must be constructed with joint_names=contract.joint_names.\n"
            f"  interface: {robot.joint_names}\n"
            f"  contract : {contract.joint_names}"
        )

    if robot.safety.max_step_rad is None or abs(robot.safety.max_step_rad - contract.max_step_rad) > 1e-6:
        raise ValueError(
            f"{ver_label} requires SafetyConfig.max_step_rad={contract.max_step_rad}, "
            f"got {robot.safety.max_step_rad}"
        )

    eff_vx = 0.0 if rcfg.mode == "stand" else float(rcfg.target_vx)
    vx_lo, vx_hi = contract.command_ranges.lin_vel_x
    if not (vx_lo - 1e-9 <= eff_vx <= vx_hi + 1e-9):
        raise ValueError(
            f"target_vx={eff_vx:.3f} m/s outside contract range [{vx_lo:.2f}, {vx_hi:.2f}] m/s"
        )

    if execute and rcfg.log_jsonl is not None and rcfg.log_jsonl.exists() and not rcfg.overwrite_log:
        raise FileExistsError(
            f"Refusing to overwrite existing log file: {rcfg.log_jsonl}. "
            "Choose a new --log-jsonl path or pass --overwrite-log explicitly."
        )

    # Mandatory pre-flight parity verification BEFORE enabling motors
    parity_report: ParityVerificationReport | None = None
    if rcfg.verify_parity:
        parity_report = verify_policy_v32(
            policy,
            contract,
            parity_npz_path=rcfg.parity_npz_path,
            atol=rcfg.verify_atol,
            rtol=rcfg.verify_rtol,
            require_parity_npz=True,
        )

    print(
        f"=== Argo {ver_label} RL Policy Runner ({'EXECUTE' if execute else 'DRY RUN'}) ===",
        file=stream,
    )
    print(f"Task           : {contract.task} (iter {contract.iteration})", file=stream)
    print(f"Policy backend : {policy.name}", file=stream)
    print(
        f"Control rate   : {contract.control_hz:.1f} Hz (dt={contract.dt * 1000.0:.2f} ms, "
        f"obs_dim={contract.obs_dim}, servo time_ms={rcfg.command_time_ms})",
        file=stream,
    )
    print(
        f"Action formula : default_joint_pos + {contract.action_scale} * clip(action, ±{rcfg.action_clip})",
        file=stream,
    )
    if rcfg.mode == "stand":
        print(
            f"Test schedule  : STAND ({rcfg.total_steps} frames = {rcfg.total_steps / contract.control_hz:.1f} s, vx=0.00 m/s)",
            file=stream,
        )
    else:
        lo_off = rcfg.walk_hold_steps - 1
        hi_off = rcfg.walk_hold_steps + 60 + rcfg.walk_plateau_steps
        print(
            f"Test schedule  : WALK-PROFILE ({rcfg.total_steps} frames = {rcfg.total_steps / contract.control_hz:.1f} s, "
            f"hold={rcfg.walk_hold_steps} frames = {rcfg.walk_hold_steps / contract.control_hz:.1f} s, "
            f"plateau={rcfg.walk_plateau_steps} frames, "
            f"vx={eff_vx:.2f} * max(0, min(i-{lo_off}, {hi_off}-i, 30))/30)",
            file=stream,
        )
    print(
        f"Gait clock     : period={contract.gait_clock.period_steps} steps, "
        f"reset_when={contract.gait_clock.reset_when!r}",
        file=stream,
    )
    print(
        f"Safety guards  : max_tilt={robot.safety.max_tilt_deg:.1f}°, "
        f"max_step={robot.safety.max_step_rad} rad, "
        f"torque_off_on_exit={robot.safety.disable_torque_on_exit}",
        file=stream,
    )
    if parity_report is not None:
        print(
            f"Parity gate    : PASS ({parity_report.parity_samples}-row max_err={parity_report.parity_max_abs_err:.2e}, "
            f"phase_err={parity_report.phase_max_abs_err:.2e}, "
            f"infer_p50={parity_report.p50_infer_ms:.3f} ms)",
            file=stream,
        )

    # Read initial live state (motors still disabled)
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
            f"WARNING: Standing tilt is {obs0.tilt_deg:.2f}° (> {rcfg.tilt_warn_deg:.1f}°).",
            file=stream,
        )

    if not execute:
        servo_deg, _applied_rad, clamped = robot.usd_rad_to_servo_deg(contract.default_joint_pos)
        preview_cmd = v32_command_for_step(
            0,
            mode=rcfg.mode,
            target_vx=eff_vx,
            hold_steps=rcfg.walk_hold_steps,
            plateau_steps=rcfg.walk_plateau_steps,
        )
        preview_clock = GaitClockV32(
            period_steps=contract.gait_clock.period_steps,
            start_tick=contract.gait_clock.start_tick,
        )
        p_step0 = preview_clock.step(preview_cmd[0])
        obs_41 = build_observation_41(
            obs0,
            contract=contract,
            cmd=preview_cmd,
            last_action=(0.0,) * contract.action_dim,
            gait_phase=p_step0.phase,
        )
        t_inf0 = time.perf_counter()
        preview_raw = policy.predict(obs_41)
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0
        clip = rcfg.action_clip
        preview_clip = tuple(max(-clip, min(clip, a)) for a in preview_raw)

        print("\nStartup default_joint_pos & step-0 preview (metadata joint order):", file=stream)
        print(
            f"  {'USD Joint':<20s} {'Cur(deg)':>9s} {'Def(deg)':>9s} {'Act(raw)':>9s} "
            f"{'Tgt(deg)':>9s}  Note",
            file=stream,
        )
        print("  " + "-" * 66, file=stream)
        for name, cur_r, def_r, act_r, act_c in zip(
            contract.joint_names,
            obs0.joint_pos_rad,
            contract.default_joint_pos,
            preview_raw,
            preview_clip,
            strict=True,
        ):
            tgt_r = def_r + contract.action_scale * act_c
            note = "clamped" if name in clamped else ""
            print(
                f"  {name:<20s} {math.degrees(cur_r):+8.2f}° {math.degrees(def_r):+8.2f}° "
                f"{act_r:+9.4f} {math.degrees(tgt_r):+8.2f}°  {note}",
                file=stream,
            )
        print(f"\nPreview inference latency: {infer_ms:.3f} ms", file=stream)
        print("Mapped Hiwonder servo targets for default_joint_pos:", file=stream)
        for j, sdeg in zip(robot.servos.config.joints, servo_deg, strict=True):
            print(f"  ID {j.servo_id:2d} ({j.name:<18s}): {sdeg:6.2f}°", file=stream)
        print(
            f"\nDry run only — tether/support the robot and pass --execute to run {ver_label}.",
            file=stream,
        )
        return PolicyRunV32Summary(
            executed=False,
            aborted=False,
            safety_tripped=False,
            stop_reason="dry_run",
            policy_name=policy.name,
            task=contract.task,
            mode=rcfg.mode,
            target_vx=eff_vx,
            control_hz=contract.control_hz,
            planned_steps=rcfg.total_steps,
            steps=0,
            elapsed_s=0.0,
            achieved_hz=0.0,
            parity_report=parity_report,
            mean_cycle_ms=0.0,
            p50_cycle_ms=0.0,
            p95_cycle_ms=0.0,
            max_cycle_ms=0.0,
            mean_infer_ms=infer_ms,
            max_infer_ms=infer_ms,
            overrun_steps=0,
            max_tilt_deg=obs0.tilt_deg,
            max_abs_raw_action=max(abs(a) for a in preview_raw),
            max_abs_clipped_action=max(abs(a) for a in preview_clip),
            action_clipped_steps=0,
            clamped_steps=0,
            slew_limited_steps=0,
            any_limited_steps=0,
            servo_read_drops=0,
            imu_errors=0,
            servo_errors=0,
            log_path=None,
        )

    # ---- Active hardware execution ----
    imu_h0 = robot.imu.health()
    srv_s0 = robot.servos.stats()
    drops0 = robot.servo_read_drops

    def _bus_error_deltas() -> tuple[int, int, int, int, int, int, int]:
        ih = robot.imu.health()
        ss = robot.servos.stats()
        i_err = (
            (ih.read_errors - imu_h0.read_errors)
            + (ih.write_errors - imu_h0.write_errors)
            + (ih.malformed_headers - imu_h0.malformed_headers)
            + (ih.hub_resets - imu_h0.hub_resets)
        )
        s_to = ss.timeouts - srv_s0.timeouts
        s_cs = ss.checksum_errors - srv_s0.checksum_errors
        s_io = ss.io_errors - srv_s0.io_errors
        s_ec = ss.echo_drops - srv_s0.echo_drops
        s_err = s_to + s_cs + s_io
        drops = robot.servo_read_drops - drops0
        return (i_err, s_err, drops, s_to, s_cs, s_io, s_ec)

    aborted = False
    safety_tripped = False
    stop_reason = "completed"
    cycle_ms_list: list[float] = []
    infer_ms_list: list[float] = []
    overrun_steps = 0
    severe_overrun_steps_gt50ms = 0
    max_tilt_deg = 0.0
    max_abs_raw_action = 0.0
    max_abs_clipped_action = 0.0
    action_clipped_steps = 0
    clamped_steps = 0
    slew_limited_steps = 0
    any_limited_steps = 0
    steps = 0
    elapsed_s = 0.0
    total_gyro_samples = 0
    max_drops_in_step = 0
    correlated_drop_steps_ge3 = 0
    bus_joints = tuple(robot.servos.config.joints)
    drops_by_bus_idx = [0] * len(bus_joints)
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

    t_loop_start = 0.0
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

        # 2. Settle at neutral crouch pose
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
            f"tilt={obs_s.tilt_deg:.2f}°",
            file=stream,
        )
        if obs_s.tilt_deg > rcfg.tilt_warn_deg:
            print(
                f"WARNING: Pre-launch tilt is {obs_s.tilt_deg:.2f}° (> {rcfg.tilt_warn_deg:.1f}°).",
                file=stream,
            )

        if not yes:
            _wait_for_launch_confirmation(
                robot,
                max_launch_tilt_deg=rcfg.max_launch_tilt_deg,
                tilt_warn_deg=rcfg.tilt_warn_deg,
                stream=stream,
                input_fn=input_fn,
                policy_label=ver_label,
            )
        elif rcfg.max_launch_tilt_deg is not None and obs_s.tilt_deg > rcfg.max_launch_tilt_deg:
            raise SafetyViolation(
                f"Pre-launch tilt {obs_s.tilt_deg:.2f}° exceeds "
                f"max_launch_tilt_deg={rcfg.max_launch_tilt_deg:.2f}°"
            )

        # Reset velocity estimator, native gyro ring, and active-loop bus baselines right before step 0
        robot.reset_velocity_estimator()
        robot.drain_imu_gyro_samples()
        imu_h0 = robot.imu.health()
        srv_s0 = robot.servos.stats()
        drops0 = robot.servo_read_drops

        print(
            f"{ver_label} policy loop ACTIVE at {contract.control_hz:.1f} Hz "
            f"({rcfg.mode}, {rcfg.total_steps} frames; Enter to mark intervention, Ctrl+C for E-stop)...",
            file=stream,
        )

        period_s = contract.dt
        budget_ms = period_s * 1000.0
        clip = rcfg.action_clip
        last_action: tuple[float, ...] = (0.0,) * contract.action_dim
        gait_clock = GaitClockV32(
            period_steps=contract.gait_clock.period_steps,
            start_tick=contract.gait_clock.start_tick,
        )

        t_loop_start = time.perf_counter()
        next_tick = t_loop_start
        next_status = t_loop_start
        status_period_s = (1.0 / rcfg.status_hz) if rcfg.status_hz > 0.0 else float("inf")

        for step_idx in range(rcfg.total_steps):
            t_step0 = time.perf_counter()
            loop_t = t_step0 - t_loop_start

            obs = robot.read_observation(check_safety=True)
            gyro_samples = robot.drain_imu_gyro_samples()
            obs_timing = robot.last_timing
            max_tilt_deg = max(max_tilt_deg, obs.tilt_deg)

            cur_cmd = v32_command_for_step(
                step_idx,
                mode=rcfg.mode,
                target_vx=eff_vx,
                hold_steps=rcfg.walk_hold_steps,
                plateau_steps=rcfg.walk_plateau_steps,
            )
            phase_step = gait_clock.step(cur_cmd[0])

            obs_41 = build_observation_41(
                obs,
                contract=contract,
                cmd=cur_cmd,
                last_action=last_action,
                gait_phase=phase_step.phase,
            )

            t_inf0 = time.perf_counter()
            raw_action = policy.predict(obs_41)
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0

            if len(raw_action) != contract.action_dim or not all(
                math.isfinite(a) for a in raw_action
            ):
                robot.emergency_stop()
                raise SafetyViolation(
                    f"{ver_label} policy emitted non-finite or malformed action at step {step_idx}: {raw_action}"
                )

            clipped_action = tuple(max(-clip, min(clip, a)) for a in raw_action)
            was_action_clipped = any(
                abs(r - c) > 1e-12 for r, c in zip(raw_action, clipped_action, strict=True)
            )

            step_max_raw = max(abs(a) for a in raw_action)
            step_max_clip = max(abs(a) for a in clipped_action)
            max_abs_raw_action = max(max_abs_raw_action, step_max_raw)
            max_abs_clipped_action = max(max_abs_clipped_action, step_max_clip)

            q_requested = tuple(
                q0 + contract.action_scale * a
                for q0, a in zip(contract.default_joint_pos, clipped_action, strict=True)
            )
            cmd_summary = robot.send_joint_targets_rad(
                q_requested,
                time_ms=rcfg.command_time_ms,
                apply_slew_limit=True,
                check_safety=True,
            )

            # Store clipped action BEFORE slew/projection as previous action
            last_action = clipped_action

            t_step1 = time.perf_counter()
            cycle_ms = (t_step1 - t_step0) * 1000.0
            is_overrun = cycle_ms > budget_ms
            imu_err_cum, srv_err_cum, drops_cum, _, _, _, _ = _bus_error_deltas()
            total_gyro_samples += len(gyro_samples)
            step_drops = 0
            for bus_idx, fresh in enumerate(obs.servo_fresh):
                if not fresh:
                    step_drops += 1
                    if bus_idx < len(drops_by_bus_idx):
                        drops_by_bus_idx[bus_idx] += 1
            if step_drops > max_drops_in_step:
                max_drops_in_step = step_drops
            if step_drops >= 3:
                correlated_drop_steps_ge3 += 1
            if cycle_ms > 50.0:
                severe_overrun_steps_gt50ms += 1

            intervention_label = poll_intervention()
            intervention_t_s: float | None = None
            if intervention_label is not None:
                intervention_t_s = time.perf_counter() - t_loop_start
                interventions.append((step_idx, round(intervention_t_s, 5), intervention_label))
                print(
                    f"[INTERVENTION #{len(interventions)} @ t={intervention_t_s:5.2f}s | step={step_idx:4d}] "
                    f"{intervention_label}",
                    file=stream,
                )

            any_lim = bool(
                was_action_clipped
                or cmd_summary.clamped_joints
                or cmd_summary.slew_limited_joints
            )
            steps += 1
            cycle_ms_list.append(cycle_ms)
            infer_ms_list.append(infer_ms)
            if is_overrun:
                overrun_steps += 1
            if was_action_clipped:
                action_clipped_steps += 1
            if cmd_summary.clamped_joints:
                clamped_steps += 1
            if cmd_summary.slew_limited_joints:
                slew_limited_steps += 1
            if any_lim:
                any_limited_steps += 1

            if log_fp is not None:
                rec = {
                    # Record discriminator & V2-compatible fields
                    "record_type": "step",
                    "policy_version": ver_tag,
                    "step": step_idx,
                    "t_s": round(loop_t, 5),
                    "cmd": [float(x) for x in cur_cmd],
                    "tilt_deg": round(obs.tilt_deg, 4),
                    "imu_age_ms": (
                        round(obs.imu_age_ms, 3) if obs.imu_age_ms is not None else None
                    ),
                    "imu_ts_ns": obs.timestamp_ns,
                    "imu_gyro_samples": [
                        [ts, seq, wx, wy, wz] for ts, seq, wx, wy, wz in gyro_samples
                    ],
                    "base_quat_wxyz": [float(x) for x in obs.base_quat_wxyz],
                    "base_ang_vel": [float(x) for x in obs.base_ang_vel],
                    "projected_gravity": [float(x) for x in obs.projected_gravity],
                    "base_lin_acc": [float(x) for x in obs.base_lin_acc],
                    "joint_pos_rad": [float(x) for x in obs.joint_pos_rad],
                    "joint_vel_rad_s": [float(x) for x in obs.joint_vel_rad_s],
                    "raw_servo_deg": [_finite_or_none(x) for x in obs.raw_servo_deg],
                    "servo_fresh": list(obs.servo_fresh),
                    "joint_fresh": list(obs.joint_fresh),
                    "action": [float(x) for x in clipped_action],
                    "q_target_rad": [float(x) for x in cmd_summary.applied_rad],
                    "cycle_ms": round(cycle_ms, 3),
                    "infer_ms": round(infer_ms, 3),
                    "overrun": is_overrun,
                    "clamped": list(cmd_summary.clamped_joints),
                    "slew_limited": list(cmd_summary.slew_limited_joints),
                    "intervention": intervention_label is not None,
                    "intervention_t_s": (
                        round(intervention_t_s, 5) if intervention_t_s is not None else None
                    ),
                    "intervention_label": intervention_label,
                    # Additional V3.2 telemetry fields
                    "gait_phase_tick": phase_step.tick_used,
                    "gait_phase_active": phase_step.active,
                    "gait_phase": [float(phase_step.phase[0]), float(phase_step.phase[1])],
                    "obs": [float(x) for x in obs_41],
                    "raw_action": [float(x) for x in raw_action],
                    "clipped_action": [float(x) for x in clipped_action],
                    "action_clipped": was_action_clipped,
                    "q_requested_rad": [float(x) for x in q_requested],
                    "q_applied_rad": [float(x) for x in cmd_summary.applied_rad],
                    "servo_targets_deg": [float(x) for x in cmd_summary.servo_targets_deg],
                    "any_limited": any_lim,
                    "imu_errors_cum": imu_err_cum,
                    "servo_errors_cum": srv_err_cum,
                    "servo_read_drops_cum": drops_cum,
                    "obs_timing_ms": (
                        {
                            "imu_ms": round(obs_timing.imu_ms, 3),
                            "servo_read_ms": round(obs_timing.servo_read_ms, 3),
                            "fk_ms": round(obs_timing.fk_ms, 3),
                            "total_ms": round(obs_timing.total_ms, 3),
                        }
                        if obs_timing is not None
                        else None
                    ),
                    "cmd_timing_ms": {
                        "ik_ms": round(cmd_summary.ik_ms, 3),
                        "servo_write_ms": round(cmd_summary.servo_write_ms, 3),
                    },
                    "stop_reason": None,
                }
                log_fp.write(json.dumps(rec) + "\n")
                log_fp.flush()

            if t_step1 >= next_status:
                print(
                    f"[t={loop_t:5.2f}s | step={step_idx:3d}/{rcfg.total_steps}] "
                    f"vx={cur_cmd[0]:+.3f} tick={phase_step.tick_used:2d}{'*' if phase_step.active else ' '} "
                    f"tilt={obs.tilt_deg:4.1f}° |a|max={step_max_clip:4.2f} "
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
        elapsed_s = max(0.0, time.perf_counter() - t_loop_start) if t_loop_start > 0.0 else 0.0
        robot.emergency_stop()
        print("\nInterrupted (Ctrl+C) — emergency STOP sent and torque DISABLED.", file=stream)
    except SafetyViolation as exc:
        aborted = True
        safety_tripped = True
        stop_reason = f"safety_violation: {exc}"
        elapsed_s = max(0.0, time.perf_counter() - t_loop_start) if t_loop_start > 0.0 else 0.0
        robot.emergency_stop()
        print(f"\nSAFETY E-STOP: {exc}", file=stream)
    except Exception as exc:
        aborted = True
        stop_reason = f"runtime_error: {exc}"
        elapsed_s = max(0.0, time.perf_counter() - t_loop_start) if t_loop_start > 0.0 else 0.0
        robot.emergency_stop()
        raise
    finally:
        (
            imu_err_final,
            srv_err_final,
            drops_final,
            srv_to_final,
            srv_cs_final,
            srv_io_final,
            srv_ec_final,
        ) = _bus_error_deltas()
        drops_by_id = {
            str(j.servo_id): drops_by_bus_idx[idx] for idx, j in enumerate(bus_joints)
        }
        sorted_cyc_f = sorted(cycle_ms_list)
        mean_cyc_f = (sum(cycle_ms_list) / len(cycle_ms_list)) if cycle_ms_list else 0.0
        mean_inf_f = (sum(infer_ms_list) / len(infer_ms_list)) if infer_ms_list else 0.0
        max_inf_f = max(infer_ms_list) if infer_ms_list else 0.0
        achieved_hz_f = (steps / elapsed_s) if (steps > 0 and elapsed_s > 0.0) else 0.0
        if log_fp is not None:
            footer = {
                "record_type": "summary",
                "policy_version": ver_tag,
                "task": contract.task,
                "iteration": contract.iteration,
                "policy_name": policy.name,
                "mode": rcfg.mode,
                "target_vx": eff_vx,
                "walk_hold_steps": rcfg.walk_hold_steps,
                "walk_plateau_steps": rcfg.walk_plateau_steps,
                "planned_steps": rcfg.total_steps,
                "steps": steps,
                "elapsed_s": round(elapsed_s, 5),
                "achieved_hz": round(achieved_hz_f, 3),
                "aborted": aborted,
                "safety_tripped": safety_tripped,
                "stop_reason": stop_reason,
                "termination_reason": stop_reason,
                "max_tilt_deg": round(max_tilt_deg, 4),
                "last_obs_tilt_deg": (
                    round(robot.last_observation.tilt_deg, 4)
                    if robot.last_observation is not None
                    else None
                ),
                "max_abs_raw_action": round(max_abs_raw_action, 5),
                "max_abs_clipped_action": round(max_abs_clipped_action, 5),
                "action_clipped_steps": action_clipped_steps,
                "clamped_steps": clamped_steps,
                "slew_limited_steps": slew_limited_steps,
                "any_limited_steps": any_limited_steps,
                "mean_cycle_ms": round(mean_cyc_f, 3),
                "p50_cycle_ms": round(_percentile(sorted_cyc_f, 50.0), 3),
                "p95_cycle_ms": round(_percentile(sorted_cyc_f, 95.0), 3),
                "max_cycle_ms": round(sorted_cyc_f[-1], 3) if sorted_cyc_f else 0.0,
                "mean_infer_ms": round(mean_inf_f, 3),
                "max_infer_ms": round(max_inf_f, 3),
                "overrun_steps": overrun_steps,
                "severe_overrun_steps_gt50ms": severe_overrun_steps_gt50ms,
                "imu_hz": round(robot.imu_hz, 3),
                "imu_gyro_sample_count": total_gyro_samples,
                "imu_errors": imu_err_final,
                "servo_read_timeout_ms": robot.config.servos.read_timeout_ms,
                "servo_max_retries": robot.config.servos.max_retries,
                "servo_errors": srv_err_final,
                "servo_timeouts": srv_to_final,
                "servo_checksum_errors": srv_cs_final,
                "servo_io_errors": srv_io_final,
                "servo_echo_drops": srv_ec_final,
                "servo_read_drops": drops_final,
                "servo_read_drops_by_id": drops_by_id,
                "max_drops_in_step": max_drops_in_step,
                "correlated_drop_steps_ge3": correlated_drop_steps_ge3,
                "interventions": [
                    {"step": st, "t_s": ts, "label": lbl} for st, ts, lbl in interventions
                ],
                "parity_report": parity_report.to_dict() if parity_report is not None else None,
            }
            log_fp.write(json.dumps(footer) + "\n")
            log_fp.flush()
            log_fp.close()

    imu_err, srv_err, drops, srv_to, srv_cs, srv_io, srv_ec = _bus_error_deltas()
    drops_by_id_final = {
        str(j.servo_id): drops_by_bus_idx[idx] for idx, j in enumerate(bus_joints)
    }
    sorted_cyc = sorted(cycle_ms_list)
    mean_cyc = (sum(cycle_ms_list) / len(cycle_ms_list)) if cycle_ms_list else 0.0
    mean_inf = (sum(infer_ms_list) / len(infer_ms_list)) if infer_ms_list else 0.0
    max_inf = max(infer_ms_list) if infer_ms_list else 0.0
    achieved_hz = (steps / elapsed_s) if (steps > 0 and elapsed_s > 0.0) else 0.0

    summary = PolicyRunV32Summary(
        executed=True,
        aborted=aborted,
        safety_tripped=safety_tripped,
        stop_reason=stop_reason,
        policy_name=policy.name,
        task=contract.task,
        mode=rcfg.mode,
        target_vx=eff_vx,
        control_hz=contract.control_hz,
        planned_steps=rcfg.total_steps,
        steps=steps,
        elapsed_s=elapsed_s,
        achieved_hz=achieved_hz,
        parity_report=parity_report,
        mean_cycle_ms=mean_cyc,
        p50_cycle_ms=_percentile(sorted_cyc, 50.0),
        p95_cycle_ms=_percentile(sorted_cyc, 95.0),
        max_cycle_ms=sorted_cyc[-1] if sorted_cyc else 0.0,
        mean_infer_ms=mean_inf,
        max_infer_ms=max_inf,
        overrun_steps=overrun_steps,
        max_tilt_deg=max_tilt_deg,
        max_abs_raw_action=max_abs_raw_action,
        max_abs_clipped_action=max_abs_clipped_action,
        action_clipped_steps=action_clipped_steps,
        clamped_steps=clamped_steps,
        slew_limited_steps=slew_limited_steps,
        any_limited_steps=any_limited_steps,
        servo_read_drops=drops,
        imu_errors=imu_err,
        servo_errors=srv_err,
        log_path=log_path_str,
        interventions=tuple(interventions),
        imu_gyro_sample_count=total_gyro_samples,
        servo_read_drops_by_id=drops_by_id_final,
        max_drops_in_step=max_drops_in_step,
        correlated_drop_steps_ge3=correlated_drop_steps_ge3,
        severe_overrun_steps_gt50ms=severe_overrun_steps_gt50ms,
        servo_timeouts=srv_to,
        servo_checksum_errors=srv_cs,
        servo_io_errors=srv_io,
        servo_echo_drops=srv_ec,
    )

    print(f"\n=== Argo {ver_label} Policy Run Summary ===", file=stream)
    print(f"  Stop reason   : {summary.stop_reason}", file=stream)
    print(f"  Mode / vx     : {summary.mode} (target_vx={summary.target_vx:.2f} m/s)", file=stream)
    print(
        f"  Steps / rate  : {summary.steps}/{summary.planned_steps} steps in {summary.elapsed_s:.2f}s "
        f"({summary.achieved_hz:.2f} Hz vs {summary.control_hz:.1f} Hz target, "
        f"overruns={summary.overrun_steps}, gt50ms={summary.severe_overrun_steps_gt50ms})",
        file=stream,
    )
    print(
        f"  Cycle timing  : mean={summary.mean_cycle_ms:.2f} ms, p50={summary.p50_cycle_ms:.2f} ms, "
        f"p95={summary.p95_cycle_ms:.2f} ms, max={summary.max_cycle_ms:.2f} ms "
        f"(infer mean={summary.mean_infer_ms:.3f} ms, max={summary.max_infer_ms:.3f} ms)",
        file=stream,
    )
    print(
        f"  Safety / load : max_tilt={summary.max_tilt_deg:.2f}°, "
        f"max|raw_a|={summary.max_abs_raw_action:.3f}, max|clip_a|={summary.max_abs_clipped_action:.3f}, "
        f"act_clip={summary.action_clipped_steps}, clamped={summary.clamped_steps}, "
        f"slew={summary.slew_limited_steps}, any_lim={summary.any_limited_steps}",
        file=stream,
    )
    nonzero_drops = {sid: cnt for sid, cnt in summary.servo_read_drops_by_id.items() if cnt > 0}
    drops_note = f" per_id={nonzero_drops}" if nonzero_drops else ""
    print(
        f"  Bus health    : imu_errors={summary.imu_errors}, "
        f"servo_errors={summary.servo_errors} (to={summary.servo_timeouts}, "
        f"csum={summary.servo_checksum_errors}, io={summary.servo_io_errors}, echo={summary.servo_echo_drops}), "
        f"drops={summary.servo_read_drops} (max/step={summary.max_drops_in_step}, "
        f"ge3_steps={summary.correlated_drop_steps_ge3}){drops_note}, "
        f"imu_gyro_samples={summary.imu_gyro_sample_count} (imu_hz={robot.imu_hz:.1f})",
        file=stream,
    )
    comms_screen_pass = (
        summary.correlated_drop_steps_ge3 == 0
        and summary.severe_overrun_steps_gt50ms == 0
        and summary.imu_errors == 0
    )
    print(
        f"  Comms screen  : {'PASS' if comms_screen_pass else 'FAIL'} "
        f"(ge3_drops={summary.correlated_drop_steps_ge3}, gt50ms={summary.severe_overrun_steps_gt50ms}, "
        f"imu_err={summary.imu_errors})",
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
