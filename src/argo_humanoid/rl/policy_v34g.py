"""Dedicated 30 Hz ONNX RL policy runner for Argo V3.4G-Cushion (43-D observation).

This module implements an isolated V3.4G deployment path while leaving the existing
39-D V1/V2 runner (``argo_humanoid.rl.policy``) and 41-D V3.2/V3.3B runner
(``argo_humanoid.rl.policy_v32``) completely unchanged.

Observation contract (43-D, raw unnormalized — normalized inside the ONNX graph):
- ``[0:3]``   ``base_ang_vel`` (rad/s, torso FLU body frame)
- ``[3:6]``   ``projected_gravity`` (unit vector, ``(0, 0, -1)`` upright)
- ``[6:9]``   ``velocity_commands`` (``[vx, vy, wz]``; current ramped command)
- ``[9:19]``  ``joint_pos_rel = q_meas - default_joint_pos`` (canonical left-then-right order)
- ``[19:29]`` ``joint_vel`` (rad/s, raw 30 Hz finite-difference ``dq/dt``; zero on step 0)
- ``[29:39]`` ``last_action`` (previous action clipped to ``[-4, 4]`` before slew/projection;
              zero at episode start, NOT reset on normal stop)
- ``[39]``    ``gait_phase`` sine (0 at rest and during preparation; ``sin(theta)`` from age 6)
- ``[40]``    ``gait_phase`` cosine (0 at rest and during preparation; ``cos(theta)`` from age 6)
- ``[41]``    ``initiation_progress`` (0 at rest; ``min((age + 1) / 36.0, 1.0)`` while ``vx > 0``)
- ``[42]``    ``preparation`` (``1.0`` for ``0 <= age < 6``, else ``0.0``)

Action processing (identical to V3.3B hardware-equivalent pipeline):
- Canonical left-then-right joint order (distinct from servo polling order).
- Clip raw policy output to ``[-4, +4]``.
- Save clipped action for observation feedback BEFORE slew limiting and ankle projection.
- ``q_requested = default_joint_pos + 0.25 * clipped_action``.
- Apply per-step slew limit (``±0.35 rad``), direct-drive joint limits, and 14-iteration
  CAD/EEPROM radial parallel ankle projection via
  ``ArgoRobotInterface.send_joint_targets_rad(..., time_ms=0)``.
- No additional filtering, smoothing, artificial delays, joint offsets, or action-scale changes.
"""

from __future__ import annotations

import json
import math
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
from .policy_v32 import _finite_or_none, _wait_for_launch_confirmation, verify_sha256sums
from .state import USD_JOINT_ORDER, PhysicalObservation

V34GMode = Literal["stand", "walk-profile"]

CANONICAL_V34G_JOINT_ORDER: tuple[str, ...] = (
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

_EXPECTED_OBS_LAYOUT_V34G: tuple[tuple[str, tuple[int, int]], ...] = (
    ("base_ang_vel", (0, 3)),
    ("projected_gravity", (3, 6)),
    ("velocity_commands", (6, 9)),
    ("joint_pos_rel", (9, 19)),
    ("joint_vel", (19, 29)),
    ("last_action", (29, 39)),
    ("gait_phase", (39, 41)),
    ("initiation_progress", (41, 42)),
    ("preparation", (42, 43)),
)


@dataclass(frozen=True)
class GaitClockV34GConfig:
    """Metadata parameters for the V3.4G preparatory + periodic gait clock."""

    period_steps: int = 30
    start_tick: int = 0
    reset_when: str = "vx <= 0"
    initial_hold_steps: int = 180
    preparation_steps: int = 6
    progress_steps: int = 36
    first_swing: str = "left"
    qualified_plateau_m_s: float = 0.18
    qualified_ramp_steps: int = 30
    reset_action_history_on_stop: bool = False

    def __post_init__(self) -> None:
        if self.period_steps != 30:
            raise ValueError(f"V3.4G requires period_steps=30, got {self.period_steps}")
        if self.start_tick != 0:
            raise ValueError(f"V3.4G requires start_tick=0, got {self.start_tick}")
        if self.initial_hold_steps < 0:
            raise ValueError(
                f"initial_hold_steps must be >= 0, got {self.initial_hold_steps}"
            )
        if self.preparation_steps != 6:
            raise ValueError(
                f"V3.4G requires preparation_steps=6, got {self.preparation_steps}"
            )
        if self.progress_steps != 36:
            raise ValueError(f"V3.4G requires progress_steps=36, got {self.progress_steps}")
        if self.first_swing != "left":
            raise ValueError(f"V3.4G requires first_swing='left', got {self.first_swing!r}")
        if self.qualified_plateau_m_s <= 0.0:
            raise ValueError(
                f"qualified_plateau_m_s must be > 0, got {self.qualified_plateau_m_s}"
            )
        if self.qualified_ramp_steps <= 0:
            raise ValueError(
                f"qualified_ramp_steps must be > 0, got {self.qualified_ramp_steps}"
            )
        if self.reset_action_history_on_stop:
            raise ValueError("V3.4G requires reset_action_history_on_stop=False")


@dataclass(frozen=True)
class GaitClockV34GStep:
    """Output of a single decision step of ``GaitClockV34G``."""

    age: int
    phase_tick: int | None
    phase_active: bool
    in_preparation: bool
    phase_sin: float
    phase_cos: float
    initiation_progress: float
    preparation: float

    @property
    def channels(self) -> tuple[float, float, float, float]:
        return (
            self.phase_sin,
            self.phase_cos,
            self.initiation_progress,
            self.preparation,
        )


class GaitClockV34G:
    """Decision-stepped V3.4G preparatory and sinusoidal gait clock.

    Contract:
    - Initialize ``age = -1``.
    - Before every inference, using the current ramped ``vx``:
      - If ``vx <= 0``:
        ``age = -1``, emit ``(0.0, 0.0, 0.0, 0.0)``.
      - Else:
        ``age += 1``
        ``progress = min((age + 1) / 36.0, 1.0)``
        - If ``age < 6`` (preparation, 6 decisions = 200 ms):
          emit ``(0.0, 0.0, progress, 1.0)``.
        - Else (active gait, starting with left swing at ``age = 6``):
          ``theta = 2 * pi * ((age - 6) % 30) / 30.0``
          emit ``(sin(theta), cos(theta), progress, 0.0)``.
    - Advances during every positive ramp-down decision and resets only when ``vx <= 0``.
    """

    def __init__(
        self,
        *,
        period_steps: int = 30,
        preparation_steps: int = 6,
        progress_steps: int = 36,
    ) -> None:
        if period_steps <= 0:
            raise ValueError(f"period_steps must be > 0, got {period_steps}")
        if preparation_steps < 0:
            raise ValueError(f"preparation_steps must be >= 0, got {preparation_steps}")
        if progress_steps <= 0:
            raise ValueError(f"progress_steps must be > 0, got {progress_steps}")
        self._period_steps = int(period_steps)
        self._preparation_steps = int(preparation_steps)
        self._progress_steps = int(progress_steps)
        self._age = -1

    @property
    def period_steps(self) -> int:
        return self._period_steps

    @property
    def preparation_steps(self) -> int:
        return self._preparation_steps

    @property
    def progress_steps(self) -> int:
        return self._progress_steps

    @property
    def age(self) -> int:
        return self._age

    def reset(self) -> None:
        self._age = -1

    def step(self, vx: float) -> GaitClockV34GStep:
        if float(vx) <= 0.0:
            self._age = -1
            return GaitClockV34GStep(
                age=-1,
                phase_tick=None,
                phase_active=False,
                in_preparation=False,
                phase_sin=0.0,
                phase_cos=0.0,
                initiation_progress=0.0,
                preparation=0.0,
            )

        self._age += 1
        progress = min((self._age + 1) / float(self._progress_steps), 1.0)
        if self._age < self._preparation_steps:
            return GaitClockV34GStep(
                age=self._age,
                phase_tick=None,
                phase_active=False,
                in_preparation=True,
                phase_sin=0.0,
                phase_cos=0.0,
                initiation_progress=progress,
                preparation=1.0,
            )

        phase_tick = (self._age - self._preparation_steps) % self._period_steps
        theta = 2.0 * math.pi * float(phase_tick) / float(self._period_steps)
        return GaitClockV34GStep(
            age=self._age,
            phase_tick=phase_tick,
            phase_active=True,
            in_preparation=False,
            phase_sin=math.sin(theta),
            phase_cos=math.cos(theta),
            initiation_progress=progress,
            preparation=0.0,
        )


def v34g_walk_profile_vx(
    step_idx: int,
    *,
    target_vx: float = 0.18,
    hold_steps: int = 180,
    ramp_steps: int = 30,
    plateau_steps: int = 30,
    cancel_step: int | None = None,
) -> float:
    """Exact zero-based V3.4G supervised walk command profile for control frame ``i``.

    ``stop_step = hold_steps + 2 * ramp_steps + plateau_steps``
    ``vx = target_vx * max(0, min(i - (hold_steps - 1), stop_step - i, ramp_steps)) / ramp_steps``
    with optional immediate cancellation to ``0.0`` for ``i >= cancel_step``.

    Reference fixture profiles (``target_vx=0.18, hold_steps=180, ramp_steps=30``):
    - Short walk (``plateau_steps=30``): ``stop_step=270``; first positive ``vx=0.006`` at ``i=180``,
      first active phase at ``i=186``, stop at ``i=270``.
    - Extended walk (``plateau_steps=240``): ``stop_step=480``.
    - Preparation cancellation (``plateau_steps=30, cancel_step=186``): positive for ``i=180..185``
      (6 prep frames), cancelled to ``0.0`` from ``i=186`` onward.
    """
    i = int(step_idx)
    if i < 0:
        raise ValueError(f"step_idx must be >= 0, got {step_idx}")
    if hold_steps < 0:
        raise ValueError(f"hold_steps must be >= 0, got {hold_steps}")
    if ramp_steps <= 0:
        raise ValueError(f"ramp_steps must be > 0, got {ramp_steps}")
    if plateau_steps < 0:
        raise ValueError(f"plateau_steps must be >= 0, got {plateau_steps}")
    if cancel_step is not None and cancel_step < 0:
        raise ValueError(f"cancel_step must be >= 0 or None, got {cancel_step}")

    if cancel_step is not None and i >= cancel_step:
        return 0.0

    stop_step = hold_steps + 2 * ramp_steps + plateau_steps
    num = max(0, min(i - (hold_steps - 1), stop_step - i, ramp_steps))
    return float(target_vx) * float(num) / float(ramp_steps)


def v34g_command_for_step(
    step_idx: int,
    *,
    mode: V34GMode,
    target_vx: float = 0.0,
    hold_steps: int = 180,
    ramp_steps: int = 30,
    plateau_steps: int = 30,
    cancel_step: int | None = None,
) -> tuple[float, float, float]:
    """Return exact ``(vx, vy, wz)`` for zero-based control frame ``step_idx``."""
    if mode == "stand":
        return (0.0, 0.0, 0.0)
    if mode == "walk-profile":
        return (
            v34g_walk_profile_vx(
                step_idx,
                target_vx=target_vx,
                hold_steps=hold_steps,
                ramp_steps=ramp_steps,
                plateau_steps=plateau_steps,
                cancel_step=cancel_step,
            ),
            0.0,
            0.0,
        )
    raise ValueError(f"Unsupported V3.4G mode: {mode!r}")


@dataclass(frozen=True)
class PolicyContractV34G:
    """Parsed V3.4G 43-D deployment contract loaded from policy metadata ``.json``."""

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
            lin_vel_x=(0.0, 0.18),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
        )
    )
    gait_clock: GaitClockV34GConfig = field(default_factory=GaitClockV34GConfig)
    onnx_path: Path | None = None
    parity_npz_path: Path | None = None
    metadata_path: Path | None = None
    iteration: int | None = None
    source_sha256: str | None = None
    test_zero_obs_action: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.obs_dim != 43:
            raise ValueError(
                f"Unsupported obs_dim={self.obs_dim}; Argo V3.4G runner requires obs_dim=43."
            )
        if self.action_dim != 10:
            raise ValueError(
                f"Unsupported action_dim={self.action_dim}; Argo V3.4G runner requires action_dim=10."
            )
        if not self.obs_normalized_in_graph:
            raise ValueError(
                "V3.4G contract must have obs_normalized_in_graph=True (normalization embedded in ONNX)."
            )
        if abs(self.control_hz - 30.0) > 1e-6:
            raise ValueError(f"V3.4G contract requires control_hz=30.0, got {self.control_hz}")
        if abs(self.action_scale - 0.25) > 1e-9:
            raise ValueError(f"V3.4G contract requires action_scale=0.25, got {self.action_scale}")
        if abs(self.action_clip - 4.0) > 1e-9:
            raise ValueError(f"V3.4G contract requires action_clip=4.0, got {self.action_clip}")
        if abs(self.max_step_rad - 0.35) > 1e-9:
            raise ValueError(f"V3.4G contract requires max_step_rad=0.35, got {self.max_step_rad}")
        if self.command_time_ms != 0:
            raise ValueError(
                f"V3.4G contract requires command_time_ms=0, got {self.command_time_ms}"
            )
        if self.joint_names != CANONICAL_V34G_JOINT_ORDER or set(self.joint_names) != set(
            USD_JOINT_ORDER
        ):
            raise ValueError(
                "V3.4G contract requires canonical left-then-right joint_names order.\n"
                f"  expected: {CANONICAL_V34G_JOINT_ORDER}\n"
                f"  actual  : {self.joint_names}"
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

    @property
    def policy_version(self) -> str:
        return "v3.4g"

    def default_joint_pos_dict(self) -> dict[str, float]:
        return dict(zip(self.joint_names, self.default_joint_pos, strict=True))

    @classmethod
    def load(cls, path: str | Path) -> PolicyContractV34G:
        """Load a V3.4G contract from its ``.json`` metadata or sibling ``.onnx`` path."""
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
                raise FileNotFoundError(f"V3.4G policy contract JSON not found: {meta_path}")

        data = json.loads(meta_path.read_text(encoding="utf-8"))

        obs_layout = data.get("obs_layout")
        if obs_layout is None:
            raise ValueError(f"V3.4G metadata {meta_path} missing required 'obs_layout'.")
        parsed_layout = tuple(
            (str(item["name"]), (int(item["slice"][0]), int(item["slice"][1])))
            for item in obs_layout
        )
        if parsed_layout != _EXPECTED_OBS_LAYOUT_V34G:
            raise ValueError(
                "V3.4G metadata obs_layout does not match the 43-D V3.4G contract.\n"
                f"  expected: {_EXPECTED_OBS_LAYOUT_V34G}\n"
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
                float(cmd_rng.get("lin_vel_x", (0.0, 0.18))[0]),
                float(cmd_rng.get("lin_vel_x", (0.0, 0.18))[1]),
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
                f"Policy contract {meta_path} missing required 'gait_clock' section for V3.4G."
            )
        gait_clock = GaitClockV34GConfig(
            period_steps=int(gc_raw.get("period_steps", 30)),
            start_tick=int(gc_raw.get("start_tick", 0)),
            reset_when=str(gc_raw.get("reset_when", "vx <= 0")),
            initial_hold_steps=int(gc_raw.get("initial_hold_steps", 180)),
            preparation_steps=int(gc_raw.get("preparation_steps", 6)),
            progress_steps=int(gc_raw.get("progress_steps", 36)),
            first_swing=str(gc_raw.get("first_swing", "left")),
            qualified_plateau_m_s=float(gc_raw.get("qualified_plateau_m_s", 0.18)),
            qualified_ramp_steps=int(gc_raw.get("qualified_ramp_steps", 30)),
            reset_action_history_on_stop=bool(gc_raw.get("reset_action_history_on_stop", False)),
        )

        ver = data.get("verification", {})
        zero_act_raw = ver.get("test_zero_obs_action")
        zero_act = tuple(float(v) for v in zero_act_raw) if zero_act_raw is not None else None

        onnx_path: Path | None = onnx_override
        if onnx_path is None and data.get("onnx_file"):
            cand = Path(data["onnx_file"])
            onnx_path = cand if cand.is_absolute() else (meta_path.parent / cand)

        parity_file = data.get("parity_file")
        if parity_file:
            p_cand = Path(parity_file)
            p_cand = p_cand if p_cand.is_absolute() else (meta_path.parent / p_cand)
        else:
            p_cand = meta_path.with_suffix(".parity.npz")
        parity_npz_path = p_cand if p_cand.exists() else None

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
            source_sha256=(
                str(data["source_sha256"]) if data.get("source_sha256") is not None else None
            ),
            test_zero_obs_action=zero_act,
        )


class OnnxPolicyV34G:
    """Single-threaded CPU ONNX Runtime wrapper dedicated to 43-D V3.4G policies."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        expected_obs_dim: int = 43,
        expected_action_dim: int = 10,
    ) -> None:
        self._path = Path(onnx_path)
        if not self._path.exists():
            raise FileNotFoundError(f"V3.4G ONNX policy file not found: {self._path}")
        try:
            import numpy as np  # type: ignore[import-not-found]
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Running the V3.4G ONNX policy requires 'numpy' and 'onnxruntime'.\n"
                "Install the optional RL runtime extra with:\n"
                "  uv sync --extra hardware --extra rl"
            ) from exc

        self._np = np
        self._ort_version = str(ort.__version__)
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
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(
                f"ONNX model {self._path} must have exactly 1 input and 1 output, "
                f"got {len(inputs)} inputs and {len(outputs)} outputs."
            )

        in0 = inputs[0]
        out0 = outputs[0]
        self._input_name = str(in0.name)
        self._output_name = str(out0.name)
        self._input_type = str(in0.type)
        self._output_type = str(out0.type)
        self._input_shape = tuple(in0.shape)
        self._output_shape = tuple(out0.shape)
        self._obs_dim = int(expected_obs_dim)
        self._action_dim = int(expected_action_dim)

        if self._input_name != "obs":
            raise ValueError(
                f"V3.4G ONNX input name must be 'obs', got {self._input_name!r}"
            )
        if self._output_name != "actions":
            raise ValueError(
                f"V3.4G ONNX output name must be 'actions', got {self._output_name!r}"
            )
        if self._input_type != "tensor(float)":
            raise ValueError(
                f"V3.4G ONNX input must be float32 ('tensor(float)'), got {self._input_type!r}"
            )
        if self._output_type != "tensor(float)":
            raise ValueError(
                f"V3.4G ONNX output must be float32 ('tensor(float)'), got {self._output_type!r}"
            )
        if (
            len(self._input_shape) != 2
            or not isinstance(self._input_shape[1], int)
            or self._input_shape[1] != self._obs_dim
        ):
            raise ValueError(
                f"V3.4G ONNX input shape mismatch: model has {self._input_shape}, "
                f"expected [batch, {self._obs_dim}]"
            )
        if (
            len(self._output_shape) != 2
            or not isinstance(self._output_shape[1], int)
            or self._output_shape[1] != self._action_dim
        ):
            raise ValueError(
                f"V3.4G ONNX output shape mismatch: model has {self._output_shape}, "
                f"expected [batch, {self._action_dim}]"
            )

    @property
    def name(self) -> str:
        return f"onnxruntime-v34g ({self._path.name})"

    @property
    def ort_version(self) -> str:
        return self._ort_version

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


def build_observation_43(
    obs: PhysicalObservation,
    *,
    contract: PolicyContractV34G,
    cmd: tuple[float, float, float],
    last_action: Sequence[float],
    clock_channels: Sequence[float],
) -> tuple[float, ...]:
    """Assemble the exact 43-D raw V3.4G policy observation vector."""
    if obs.joint_names != contract.joint_names:
        raise ValueError(
            "Observation joint_names order does not match PolicyContractV34G.joint_names.\n"
            f"  obs     : {obs.joint_names}\n"
            f"  contract: {contract.joint_names}"
        )
    if len(last_action) != contract.action_dim:
        raise ValueError(
            f"Expected {contract.action_dim} last_action entries, got {len(last_action)}"
        )
    if len(clock_channels) != 4:
        raise ValueError(
            f"Expected 4 V3.4G clock entries (sin, cos, progress, prep), got {len(clock_channels)}"
        )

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
        float(clock_channels[0]),
        float(clock_channels[1]),
        float(clock_channels[2]),
        float(clock_channels[3]),
    )


@dataclass(frozen=True)
class ParityVerificationV34GReport:
    """Result of full V3.4G offline parity, clock reconstruction, runner replay, and latency checks."""

    sha256_checked: bool
    sha256_files: int
    ort_version: str | None
    providers: tuple[str, ...]
    input_name: str | None
    input_shape: tuple[Any, ...]
    output_name: str | None
    output_shape: tuple[Any, ...]
    zero_obs_max_abs_err: float | None
    parity_samples: int
    direct_action_max_abs_err: float
    direct_action_mean_abs_err: float
    runner_replay_action_max_abs_err: float
    runner_replay_action_mean_abs_err: float
    runner_replay_obs_max_abs_err: float
    clock_max_abs_err: float
    walk_cmd_max_abs_err: float
    last_action_max_abs_err: float
    mean_infer_ms: float
    p50_infer_ms: float
    p95_infer_ms: float
    p99_infer_ms: float
    max_infer_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _make_replay_physical_obs(
    contract: PolicyContractV34G,
    obs_row: Sequence[float],
) -> PhysicalObservation:
    """Construct a ``PhysicalObservation`` from fixture sensor channels ``[0:6]`` and ``[9:29]``."""
    q_meas = tuple(
        float(q_rel) + q0
        for q_rel, q0 in zip(obs_row[9:19], contract.default_joint_pos, strict=True)
    )
    q_vel = tuple(float(v) for v in obs_row[19:29])
    return PhysicalObservation(
        timestamp_ns=0,
        imu_age_ms=0.0,
        base_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        base_ang_vel=(float(obs_row[0]), float(obs_row[1]), float(obs_row[2])),
        projected_gravity=(float(obs_row[3]), float(obs_row[4]), float(obs_row[5])),
        base_lin_acc=(0.0, 0.0, 9.81),
        joint_names=contract.joint_names,
        joint_pos_rad=q_meas,
        joint_vel_rad_s=q_vel,
        raw_servo_deg=(120.0,) * 10,
        servo_fresh=(True,) * 10,
        joint_fresh=(True,) * 10,
    )


def verify_policy_v34g(
    policy: PolicyBackend,
    contract: PolicyContractV34G,
    *,
    parity_npz_path: str | Path | None = None,
    atol: float = 1e-5,
    clock_atol: float = 1e-6,
    cmd_atol: float = 1e-7,
    require_parity_npz: bool = True,
) -> ParityVerificationV34GReport:
    """Verify V3.4G numerical parity, 4-profile runner replay, clock, history, and latency.

    Checks:
    1. ``SHA256SUMS`` if present alongside the contract metadata.
    2. Zero-observation vector against ``contract.test_zero_obs_action`` (``<= atol``).
    3. Direct batch-1 inference across all 2,880 rows of ``argo_sim2real_v34g_30hz.parity.npz``
       (``<= atol``, all finite) and CPU latency distribution (``p50/p95/p99/max``).
    4. Independent runner replay across the 4 interleaved 720-frame profiles
       (``[0::4]`` stand, ``[1::4]`` short 0.18 walk, ``[2::4]`` extended 0.18 walk,
       ``[3::4]`` preparation cancellation at ``i=186``) using ``v34g_command_for_step``,
       ``GaitClockV34G``, ``build_observation_43``, and the runner's own clipped
       ``last_action`` feedback — with zero history leaked across profiles and NO reset
       of ``last_action`` on normal stop:
       - Command schedule error ``<= 1e-7``.
       - Clock reconstruction error ``<= 1e-6``.
       - Clipped previous-action feedback error ``<= 1e-5``.
       - Runner-replayed raw action error ``<= 1e-5``.
    5. Exact boundary transition checks (first positive command at ``i=180``,
       preparation-to-swing at ``i=185 -> 186``, positive ramp-down advance, normal stop
       clock reset + preserved action history at ``i=270``/``480``, cancellation at ``i=186``,
       and clean restart after cancellation).
    """
    import numpy as np  # type: ignore[import-not-found]

    sha_checked = False
    sha_files = 0
    if contract.metadata_path is not None:
        sha_checked, sha_files = verify_sha256sums(contract.metadata_path.parent)

    is_ort = isinstance(policy, OnnxPolicyV34G)
    ort_version = policy.ort_version if is_ort else None
    providers = policy.providers if is_ort else ()
    input_name = policy.input_name if is_ort else None
    input_shape = policy.input_shape if is_ort else ()
    output_name = policy.output_name if is_ort else None
    output_shape = policy.output_shape if is_ort else ()

    # 1. Zero-obs check
    zero_err: float | None = None
    if contract.test_zero_obs_action is not None:
        actual0 = policy.predict((0.0,) * contract.obs_dim)
        if len(actual0) != contract.action_dim or not all(math.isfinite(v) for v in actual0):
            raise RuntimeError(f"V3.4G zero-obs output invalid: {actual0}")
        zero_err = max(
            abs(a - e) for a, e in zip(actual0, contract.test_zero_obs_action, strict=True)
        )
        if zero_err > atol:
            raise RuntimeError(
                f"V3.4G zero-obs parity check FAILED (max_abs_err={zero_err:.6e} > {atol:.1e}).\n"
                f"  Expected: {[round(x, 6) for x in contract.test_zero_obs_action]}\n"
                f"  Actual  : {[round(x, 6) for x in actual0]}"
            )

    npz_path = Path(parity_npz_path) if parity_npz_path is not None else contract.parity_npz_path
    if npz_path is None or not npz_path.exists():
        if require_parity_npz:
            raise FileNotFoundError(
                f"V3.4G parity NPZ file not found (expected {npz_path}). "
                "Pass --parity-npz <path-to-argo_sim2real_v34g_30hz.parity.npz>."
            )
        return ParityVerificationV34GReport(
            sha256_checked=sha_checked,
            sha256_files=sha_files,
            ort_version=ort_version,
            providers=providers,
            input_name=input_name,
            input_shape=input_shape,
            output_name=output_name,
            output_shape=output_shape,
            zero_obs_max_abs_err=zero_err,
            parity_samples=0,
            direct_action_max_abs_err=0.0,
            direct_action_mean_abs_err=0.0,
            runner_replay_action_max_abs_err=0.0,
            runner_replay_action_mean_abs_err=0.0,
            runner_replay_obs_max_abs_err=0.0,
            clock_max_abs_err=0.0,
            walk_cmd_max_abs_err=0.0,
            last_action_max_abs_err=0.0,
            mean_infer_ms=0.0,
            p50_infer_ms=0.0,
            p95_infer_ms=0.0,
            p99_infer_ms=0.0,
            max_infer_ms=0.0,
        )

    with np.load(npz_path, allow_pickle=False) as data:
        if "obs" not in data or "actions" not in data:
            raise RuntimeError(
                f"Parity NPZ {npz_path} must contain 'obs' and 'actions' arrays, got {list(data.keys())}"
            )
        obs_arr = data["obs"]
        ref_arr = data["actions"]

    if obs_arr.ndim != 2 or obs_arr.shape != (2880, contract.obs_dim):
        raise RuntimeError(
            f"V3.4G parity NPZ obs shape {obs_arr.shape} does not match expected (2880, {contract.obs_dim})"
        )
    if ref_arr.ndim != 2 or ref_arr.shape != (2880, contract.action_dim):
        raise RuntimeError(
            f"V3.4G parity NPZ actions shape {ref_arr.shape} does not match expected (2880, {contract.action_dim})"
        )
    if obs_arr.dtype != np.float32 or ref_arr.dtype != np.float32:
        raise RuntimeError(
            f"Parity NPZ must be float32, got obs={obs_arr.dtype}, actions={ref_arr.dtype}"
        )
    if not np.isfinite(obs_arr).all() or not np.isfinite(ref_arr).all():
        raise RuntimeError(f"Parity NPZ {npz_path} contains non-finite values")

    # 2. Direct batch-1 parity & latency measurement across all 2,880 rows
    n_samples = int(obs_arr.shape[0])
    direct_preds = np.empty_like(ref_arr, dtype=np.float32)
    lat_ms: list[float] = []
    for idx in range(n_samples):
        t0 = time.perf_counter_ns()
        out_t = policy.predict(obs_arr[idx])
        lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
        direct_preds[idx, :] = out_t

    if not np.isfinite(direct_preds).all():
        raise RuntimeError("V3.4G ONNX policy emitted non-finite outputs during parity replay")

    direct_diff = np.abs(direct_preds - ref_arr)
    direct_max_err = float(np.max(direct_diff))
    direct_mean_err = float(np.mean(direct_diff))
    if direct_max_err > atol:
        worst_idx = int(np.argmax(np.max(direct_diff, axis=1)))
        raise RuntimeError(
            f"V3.4G {n_samples}-sample direct parity check FAILED on {npz_path} "
            f"(max_abs_err={direct_max_err:.6e} > {atol:.1e}, worst_row={worst_idx})."
        )

    # 3. Independent 4-profile runner replay (no history shared across profiles)
    # Profile j: (mode, target_vx, plateau_steps, cancel_step)
    profile_specs: tuple[tuple[V34GMode, float, int, int | None], ...] = (
        ("stand", 0.0, 0, None),
        ("walk-profile", 0.18, 30, None),
        ("walk-profile", 0.18, 240, None),
        ("walk-profile", 0.18, 30, 186),
    )

    clock_max_err = 0.0
    walk_cmd_max_err = 0.0
    last_act_max_err = 0.0
    replay_obs_max_err = 0.0
    replay_preds = np.empty_like(ref_arr, dtype=np.float32)
    clip = contract.action_clip

    for prof_idx, (mode, tgt_vx, plat_steps, cancel_step) in enumerate(profile_specs):
        sub_obs = obs_arr[prof_idx::4]
        clock = GaitClockV34G(
            period_steps=contract.gait_clock.period_steps,
            preparation_steps=contract.gait_clock.preparation_steps,
            progress_steps=contract.gait_clock.progress_steps,
        )
        last_action: tuple[float, ...] = (0.0,) * contract.action_dim

        for frame_i in range(sub_obs.shape[0]):
            cur_cmd = v34g_command_for_step(
                frame_i,
                mode=mode,
                target_vx=tgt_vx,
                hold_steps=contract.gait_clock.initial_hold_steps,
                ramp_steps=contract.gait_clock.qualified_ramp_steps,
                plateau_steps=plat_steps,
                cancel_step=cancel_step,
            )
            walk_cmd_max_err = max(
                walk_cmd_max_err,
                abs(cur_cmd[0] - float(sub_obs[frame_i, 6])),
                abs(cur_cmd[1] - float(sub_obs[frame_i, 7])),
                abs(cur_cmd[2] - float(sub_obs[frame_i, 8])),
            )

            c_step = clock.step(cur_cmd[0])
            c_ch = c_step.channels
            clock_max_err = max(
                clock_max_err,
                abs(c_ch[0] - float(sub_obs[frame_i, 39])),
                abs(c_ch[1] - float(sub_obs[frame_i, 40])),
                abs(c_ch[2] - float(sub_obs[frame_i, 41])),
                abs(c_ch[3] - float(sub_obs[frame_i, 42])),
            )

            # Verify explicit transition invariants on exact frames
            if (
                prof_idx in (1, 2, 3)
                and frame_i == 180
                and (abs(cur_cmd[0] - 0.006) > 1e-9 or c_step.age != 0 or not c_step.in_preparation)
            ):
                raise RuntimeError(
                    f"Profile {prof_idx} frame 180 first-positive invariant failed: "
                    f"cmd={cur_cmd}, clock={c_step}"
                )
            if (
                prof_idx in (1, 2)
                and frame_i == 186
                and (
                    c_step.age != 6
                    or not c_step.phase_active
                    or c_step.in_preparation
                    or c_step.phase_tick != 0
                )
            ):
                raise RuntimeError(
                    f"Profile {prof_idx} frame 186 prep-to-swing invariant failed: clock={c_step}"
                )
            if prof_idx == 1 and frame_i == 270:
                if cur_cmd[0] != 0.0 or c_step.age != -1 or c_ch != (0.0, 0.0, 0.0, 0.0):
                    raise RuntimeError(
                        f"Profile 1 frame 270 normal-stop clock reset failed: cmd={cur_cmd}, clock={c_step}"
                    )
                if max(abs(a) for a in last_action) == 0.0:
                    raise RuntimeError("Profile 1 frame 270 unexpectedly zeroed last_action on stop")
            if prof_idx == 3 and frame_i == 186:
                if cur_cmd[0] != 0.0 or c_step.age != -1 or c_ch != (0.0, 0.0, 0.0, 0.0):
                    raise RuntimeError(
                        f"Profile 3 frame 186 cancellation clock reset failed: cmd={cur_cmd}, clock={c_step}"
                    )
                if max(abs(a) for a in last_action) == 0.0:
                    raise RuntimeError(
                        "Profile 3 frame 186 unexpectedly zeroed last_action on cancellation"
                    )

            last_act_err_step = max(
                abs(a - float(b))
                for a, b in zip(last_action, sub_obs[frame_i, 29:39], strict=True)
            )
            last_act_max_err = max(last_act_max_err, last_act_err_step)

            phys_obs = _make_replay_physical_obs(contract, sub_obs[frame_i])
            rebuilt_obs = build_observation_43(
                phys_obs,
                contract=contract,
                cmd=cur_cmd,
                last_action=last_action,
                clock_channels=c_ch,
            )
            obs_err_step = max(
                abs(a - float(b)) for a, b in zip(rebuilt_obs, sub_obs[frame_i], strict=True)
            )
            replay_obs_max_err = max(replay_obs_max_err, obs_err_step)

            raw_out = policy.predict(rebuilt_obs)
            replay_preds[prof_idx + 4 * frame_i, :] = raw_out
            # Runner stores clipped action BEFORE slew/projection and NEVER resets on normal stop
            last_action = tuple(max(-clip, min(clip, a)) for a in raw_out)

    replay_diff = np.abs(replay_preds - ref_arr)
    replay_max_err = float(np.max(replay_diff))
    replay_mean_err = float(np.mean(replay_diff))

    if walk_cmd_max_err > cmd_atol:
        raise RuntimeError(
            f"V3.4G command schedule parity FAILED: max_err={walk_cmd_max_err:.6e} > {cmd_atol:.1e}"
        )
    if clock_max_err > clock_atol:
        raise RuntimeError(
            f"V3.4G clock reconstruction parity FAILED: max_err={clock_max_err:.6e} > {clock_atol:.1e}"
        )
    if last_act_max_err > atol:
        raise RuntimeError(
            f"V3.4G previous-action feedback parity FAILED: max_err={last_act_max_err:.6e} > {atol:.1e}"
        )
    if replay_max_err > atol:
        worst_idx = int(np.argmax(np.max(replay_diff, axis=1)))
        raise RuntimeError(
            f"V3.4G runner replay action parity FAILED: max_err={replay_max_err:.6e} > {atol:.1e} "
            f"(worst_row={worst_idx})"
        )

    # 4. Cancellation-and-restart verification on GaitClockV34G
    restart_clk = GaitClockV34G(
        period_steps=contract.gait_clock.period_steps,
        preparation_steps=contract.gait_clock.preparation_steps,
        progress_steps=contract.gait_clock.progress_steps,
    )
    for k in range(6):
        s_prep = restart_clk.step(0.006 * (k + 1))
        if s_prep.age != k or not s_prep.in_preparation or s_prep.preparation != 1.0:
            raise RuntimeError(f"Cancellation pre-step {k} failed: {s_prep}")
    s_cancel = restart_clk.step(0.0)
    if s_cancel.age != -1 or s_cancel.channels != (0.0, 0.0, 0.0, 0.0):
        raise RuntimeError(f"Cancellation reset failed: {s_cancel}")
    s_restart0 = restart_clk.step(0.006)
    if (
        s_restart0.age != 0
        or not s_restart0.in_preparation
        or abs(s_restart0.initiation_progress - 1.0 / 36.0) > 1e-12
        or s_restart0.preparation != 1.0
        or (s_restart0.phase_sin, s_restart0.phase_cos) != (0.0, 0.0)
    ):
        raise RuntimeError(f"Restart after cancellation failed at age 0: {s_restart0}")
    for _ in range(5):
        restart_clk.step(0.05)
    s_restart6 = restart_clk.step(0.05)
    if (
        s_restart6.age != 6
        or not s_restart6.phase_active
        or s_restart6.phase_tick != 0
        or abs(s_restart6.phase_sin) > 1e-12
        or abs(s_restart6.phase_cos - 1.0) > 1e-12
        or abs(s_restart6.initiation_progress - 7.0 / 36.0) > 1e-12
        or s_restart6.preparation != 0.0
    ):
        raise RuntimeError(f"Restart after cancellation failed at age 6: {s_restart6}")

    sorted_lat = sorted(lat_ms)
    return ParityVerificationV34GReport(
        sha256_checked=sha_checked,
        sha256_files=sha_files,
        ort_version=ort_version,
        providers=providers,
        input_name=input_name,
        input_shape=input_shape,
        output_name=output_name,
        output_shape=output_shape,
        zero_obs_max_abs_err=zero_err,
        parity_samples=n_samples,
        direct_action_max_abs_err=direct_max_err,
        direct_action_mean_abs_err=direct_mean_err,
        runner_replay_action_max_abs_err=replay_max_err,
        runner_replay_action_mean_abs_err=replay_mean_err,
        runner_replay_obs_max_abs_err=replay_obs_max_err,
        clock_max_abs_err=clock_max_err,
        walk_cmd_max_abs_err=walk_cmd_max_err,
        last_action_max_abs_err=last_act_max_err,
        mean_infer_ms=sum(sorted_lat) / len(sorted_lat),
        p50_infer_ms=_percentile(sorted_lat, 50.0),
        p95_infer_ms=_percentile(sorted_lat, 95.0),
        p99_infer_ms=_percentile(sorted_lat, 99.0),
        max_infer_ms=sorted_lat[-1],
    )


def verify_offline_runner_v34g(
    robot_cfg: RobotConfig,
    contract: PolicyContractV34G,
    policy: PolicyBackend,
    *,
    parity_npz_path: str | Path | None = None,
    out: TextIO | None = None,
) -> ParityVerificationV34GReport:
    """Run the complete motor-disabled V3.4G offline verification gate.

    Zero actuator or servo bus access: uses only ``MockImu`` and
    ``MockServoBus(torque_enabled=False)``.
    """
    stream = out if out is not None else sys.stdout
    report = verify_policy_v34g(
        policy,
        contract,
        parity_npz_path=parity_npz_path,
        atol=1e-5,
        clock_atol=1e-6,
        cmd_atol=1e-7,
        require_parity_npz=True,
    )

    # Verify runner observation ordering, canonical-vs-bus mapping, default neutral pose,
    # and V3.3B-equivalent action processing pipeline offline without hardware access.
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
        servo_deg, _applied_rad, clamped = mock_robot.usd_rad_to_servo_deg(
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

        mock_robot.move_to_usd_pose(contract.default_joint_pos, time_ms=0, wait=False)
        mock_robot.reset_velocity_estimator()
        obs0 = mock_robot.read_observation(check_safety=True)
        if any(abs(v) > 1e-12 for v in obs0.joint_vel_rad_s):
            raise RuntimeError(
                f"Expected exact zero joint velocity on step 0, got {obs0.joint_vel_rad_s}"
            )

        clk = GaitClockV34G(
            period_steps=contract.gait_clock.period_steps,
            preparation_steps=contract.gait_clock.preparation_steps,
            progress_steps=contract.gait_clock.progress_steps,
        )
        c0 = clk.step(0.0)
        vec43 = build_observation_43(
            obs0,
            contract=contract,
            cmd=(0.0, 0.0, 0.0),
            last_action=(0.0,) * 10,
            clock_channels=c0.channels,
        )
        if len(vec43) != 43:
            raise RuntimeError(f"Expected 43-D observation, got {len(vec43)}")
        raw_act = policy.predict(vec43)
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

    print("=== Argo V3.4G Offline Verification Gate: PASS ===", file=stream)
    print(f"Task                 : {contract.task} (iter {contract.iteration})", file=stream)
    print(f"Policy               : {policy.name}", file=stream)
    if report.ort_version:
        print(f"ONNX Runtime         : {report.ort_version}", file=stream)
    if report.providers:
        print(f"ORT providers        : {list(report.providers)}", file=stream)
    if report.input_name is not None and report.output_name is not None:
        print(
            f"I/O tensors          : {report.input_name} {list(report.input_shape)} -> "
            f"{report.output_name} {list(report.output_shape)}",
            file=stream,
        )
    print(
        f"SHA256SUMS           : {'PASS (' + str(report.sha256_files) + ' files)' if report.sha256_checked else 'not present in metadata dir'}",
        file=stream,
    )
    if report.zero_obs_max_abs_err is not None:
        print(
            f"Zero-obs parity      : PASS (max_abs_err={report.zero_obs_max_abs_err:.3e})",
            file=stream,
        )
    print(
        f"Direct NPZ parity    : PASS ({report.parity_samples} rows, "
        f"max_abs_err={report.direct_action_max_abs_err:.3e}, "
        f"mean={report.direct_action_mean_abs_err:.3e})",
        file=stream,
    )
    print(
        f"Runner 4-stream play : PASS (max_action_err={report.runner_replay_action_max_abs_err:.3e}, "
        f"max_obs_err={report.runner_replay_obs_max_abs_err:.3e}, "
        f"max_clock_err={report.clock_max_abs_err:.3e}, "
        f"max_cmd_err={report.walk_cmd_max_abs_err:.3e}, "
        f"max_last_act_err={report.last_action_max_abs_err:.3e})",
        file=stream,
    )
    print(
        f"Batch-1 CPU latency  : mean={report.mean_infer_ms:.3f} ms, "
        f"p50={report.p50_infer_ms:.3f} ms, p95={report.p95_infer_ms:.3f} ms, "
        f"p99={report.p99_infer_ms:.3f} ms, max={report.max_infer_ms:.3f} ms",
        file=stream,
    )
    print(
        f"Default pose IK/FK   : PASS (clamped=0, max_roundtrip_err={rt_err_deg:.4f}°, "
        f"step0_clamped={list(cmd_sum.clamped_joints)}, step0_slew={list(cmd_sum.slew_limited_joints)})",
        file=stream,
    )
    print("Default pose servo mapping (bus order):", file=stream)
    for j, sdeg in zip(robot_cfg.servos.joints, servo_deg, strict=True):
        print(
            f"  ID {j.servo_id:2d} ({j.name:<18s}): {sdeg:6.2f}° (limits [{j.min_deg:.1f}°, {j.max_deg:.1f}°])",
            file=stream,
        )

    return report


@dataclass(frozen=True)
class PolicyRunnerV34GConfig:
    """Execution parameters for ``run_policy_v34g``."""

    mode: V34GMode = "stand"
    target_vx: float = 0.0
    total_steps: int = 600
    walk_hold_steps: int = 180
    walk_ramp_steps: int = 30
    walk_plateau_steps: int = 30
    walk_cancel_step: int | None = None
    standup_ms: int = 1500
    settle_s: float = 1.0
    action_clip: float = 4.0
    command_time_ms: int = 0
    tilt_warn_deg: float = 2.5
    max_launch_tilt_deg: float | None = None
    verify_parity: bool = True
    parity_npz_path: Path | None = None
    verify_atol: float = 1e-5
    verify_clock_atol: float = 1e-6
    status_hz: float = 2.0
    log_jsonl: Path | None = None
    overwrite_log: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("stand", "walk-profile"):
            raise ValueError(
                f"Unsupported V3.4G mode {self.mode!r}; expected 'stand' or 'walk-profile'."
            )
        if self.mode == "stand" and abs(self.target_vx) > 1e-9:
            raise ValueError(f"mode='stand' requires target_vx=0.0, got {self.target_vx}")
        if self.mode == "walk-profile":
            if self.target_vx <= 0.0:
                raise ValueError(
                    f"mode='walk-profile' requires target_vx > 0, got {self.target_vx}"
                )
            if self.target_vx > 0.18 + 1e-9:
                raise ValueError(
                    f"Refusing target_vx={self.target_vx:.3f} m/s (> 0.18 m/s qualified plateau). "
                    "V3.4G qualified forward plateau is 0.18 m/s; do not substitute 0.20 m/s."
                )
        if self.total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {self.total_steps}")
        if self.walk_hold_steps < 0:
            raise ValueError(f"walk_hold_steps must be >= 0, got {self.walk_hold_steps}")
        if self.walk_ramp_steps <= 0:
            raise ValueError(f"walk_ramp_steps must be > 0, got {self.walk_ramp_steps}")
        if self.walk_plateau_steps < 0:
            raise ValueError(f"walk_plateau_steps must be >= 0, got {self.walk_plateau_steps}")
        if self.walk_cancel_step is not None and self.walk_cancel_step < 0:
            raise ValueError(
                f"walk_cancel_step must be >= 0 or None, got {self.walk_cancel_step}"
            )
        if self.standup_ms < 0:
            raise ValueError(f"standup_ms must be >= 0, got {self.standup_ms}")
        if self.settle_s < 0.0:
            raise ValueError(f"settle_s must be >= 0, got {self.settle_s}")
        if abs(self.action_clip - 4.0) > 1e-9:
            raise ValueError(f"V3.4G requires action_clip=4.0, got {self.action_clip}")
        if self.command_time_ms != 0:
            raise ValueError(f"V3.4G requires command_time_ms=0, got {self.command_time_ms}")
        if self.max_launch_tilt_deg is not None and self.max_launch_tilt_deg <= 0.0:
            raise ValueError(
                f"max_launch_tilt_deg must be > 0 or None, got {self.max_launch_tilt_deg}"
            )


@dataclass(frozen=True)
class PolicyRunV34GSummary:
    """Telemetry and health summary returned by ``run_policy_v34g``."""

    executed: bool
    aborted: bool
    safety_tripped: bool
    stop_reason: str
    policy_name: str
    task: str
    mode: V34GMode
    target_vx: float
    control_hz: float
    planned_steps: int
    steps: int
    elapsed_s: float
    achieved_hz: float
    parity_report: ParityVerificationV34GReport | None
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


def run_policy_v34g(
    robot: ArgoRobotInterface,
    contract: PolicyContractV34G,
    policy: PolicyBackend,
    cfg: PolicyRunnerV34GConfig | None = None,
    *,
    execute: bool = False,
    yes: bool = False,
    out: TextIO | None = None,
    input_fn: Callable[[str], str] = input,
    intervention_poller: Callable[[], str | None] | None = None,
) -> PolicyRunV34GSummary:
    """Preview or execute the dedicated V3.4G 43-D policy on ``ArgoRobotInterface``."""
    stream = out if out is not None else sys.stdout
    rcfg = cfg or PolicyRunnerV34GConfig()
    ver_tag = contract.policy_version
    ver_label = ver_tag.upper()

    if robot.joint_names != contract.joint_names:
        raise ValueError(
            "ArgoRobotInterface must be constructed with joint_names=contract.joint_names.\n"
            f"  interface: {robot.joint_names}\n"
            f"  contract : {contract.joint_names}"
        )

    if (
        robot.safety.max_step_rad is None
        or abs(robot.safety.max_step_rad - contract.max_step_rad) > 1e-6
    ):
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
    parity_report: ParityVerificationV34GReport | None = None
    if rcfg.verify_parity:
        parity_report = verify_policy_v34g(
            policy,
            contract,
            parity_npz_path=rcfg.parity_npz_path,
            atol=rcfg.verify_atol,
            clock_atol=rcfg.verify_clock_atol,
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
        hi_off = rcfg.walk_hold_steps + 2 * rcfg.walk_ramp_steps + rcfg.walk_plateau_steps
        cancel_note = (
            f", cancel_step={rcfg.walk_cancel_step}" if rcfg.walk_cancel_step is not None else ""
        )
        print(
            f"Test schedule  : WALK-PROFILE ({rcfg.total_steps} frames = {rcfg.total_steps / contract.control_hz:.1f} s, "
            f"hold={rcfg.walk_hold_steps}, ramp={rcfg.walk_ramp_steps}, plateau={rcfg.walk_plateau_steps}{cancel_note}, "
            f"vx={eff_vx:.2f} * max(0, min(i-{lo_off}, {hi_off}-i, {rcfg.walk_ramp_steps}))/{rcfg.walk_ramp_steps})",
            file=stream,
        )
    print(
        f"Gait clock     : prep={contract.gait_clock.preparation_steps} steps, "
        f"period={contract.gait_clock.period_steps} steps, "
        f"progress={contract.gait_clock.progress_steps} steps, "
        f"first_swing={contract.gait_clock.first_swing}, reset_when={contract.gait_clock.reset_when!r}",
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
            f"Parity gate    : PASS ({parity_report.parity_samples}-row "
            f"direct_err={parity_report.direct_action_max_abs_err:.2e}, "
            f"replay_err={parity_report.runner_replay_action_max_abs_err:.2e}, "
            f"clock_err={parity_report.clock_max_abs_err:.2e}, "
            f"infer_p50={parity_report.p50_infer_ms:.3f} ms, p99={parity_report.p99_infer_ms:.3f} ms)",
            file=stream,
        )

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
        preview_cmd = v34g_command_for_step(
            0,
            mode=rcfg.mode,
            target_vx=eff_vx,
            hold_steps=rcfg.walk_hold_steps,
            ramp_steps=rcfg.walk_ramp_steps,
            plateau_steps=rcfg.walk_plateau_steps,
            cancel_step=rcfg.walk_cancel_step,
        )
        preview_clock = GaitClockV34G(
            period_steps=contract.gait_clock.period_steps,
            preparation_steps=contract.gait_clock.preparation_steps,
            progress_steps=contract.gait_clock.progress_steps,
        )
        c_step0 = preview_clock.step(preview_cmd[0])
        obs_43 = build_observation_43(
            obs0,
            contract=contract,
            cmd=preview_cmd,
            last_action=(0.0,) * contract.action_dim,
            clock_channels=c_step0.channels,
        )
        t_inf0 = time.perf_counter()
        preview_raw = policy.predict(obs_43)
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0
        clip = rcfg.action_clip
        preview_clip = tuple(max(-clip, min(clip, a)) for a in preview_raw)

        print("\nStartup default_joint_pos & step-0 preview (canonical joint order):", file=stream)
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
        return PolicyRunV34GSummary(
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
        gait_clock = GaitClockV34G(
            period_steps=contract.gait_clock.period_steps,
            preparation_steps=contract.gait_clock.preparation_steps,
            progress_steps=contract.gait_clock.progress_steps,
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

            cur_cmd = v34g_command_for_step(
                step_idx,
                mode=rcfg.mode,
                target_vx=eff_vx,
                hold_steps=rcfg.walk_hold_steps,
                ramp_steps=rcfg.walk_ramp_steps,
                plateau_steps=rcfg.walk_plateau_steps,
                cancel_step=rcfg.walk_cancel_step,
            )
            clock_step = gait_clock.step(cur_cmd[0])

            obs_43 = build_observation_43(
                obs,
                contract=contract,
                cmd=cur_cmd,
                last_action=last_action,
                clock_channels=clock_step.channels,
            )

            t_inf0 = time.perf_counter()
            raw_action = policy.predict(obs_43)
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

            # Save clipped action BEFORE slew/projection; do NOT reset on normal stop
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
                    # V3.4G 4-channel clock telemetry
                    "clock_age": clock_step.age,
                    "gait_phase_tick": clock_step.phase_tick,
                    "gait_phase_active": clock_step.phase_active,
                    "in_preparation": clock_step.in_preparation,
                    "gait_phase": [float(clock_step.phase_sin), float(clock_step.phase_cos)],
                    "initiation_progress": float(clock_step.initiation_progress),
                    "preparation": float(clock_step.preparation),
                    "obs": [float(x) for x in obs_43],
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
                phase_tag = (
                    "P"
                    if clock_step.in_preparation
                    else ("*" if clock_step.phase_active else " ")
                )
                tick_str = f"{clock_step.phase_tick:2d}" if clock_step.phase_tick is not None else "--"
                print(
                    f"[t={loop_t:5.2f}s | step={step_idx:3d}/{rcfg.total_steps}] "
                    f"vx={cur_cmd[0]:+.3f} age={clock_step.age:3d} tick={tick_str}{phase_tag} "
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
                "source_sha256": contract.source_sha256,
                "policy_name": policy.name,
                "mode": rcfg.mode,
                "target_vx": eff_vx,
                "walk_hold_steps": rcfg.walk_hold_steps,
                "walk_ramp_steps": rcfg.walk_ramp_steps,
                "walk_plateau_steps": rcfg.walk_plateau_steps,
                "walk_cancel_step": rcfg.walk_cancel_step,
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

    summary = PolicyRunV34GSummary(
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
