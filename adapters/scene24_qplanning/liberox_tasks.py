"""Multi-task LIBERO-X suite for the original Q-Planning runners.

Each task is a platform task snapshot (``task.json``, ``task.bddl``, ``initial_states.init``)
stored under ``$LIBEROX_TASK_RESOURCES/<tag>/task_snapshot``. The simulator is LIBERO-X
itself, so its extension objects, fixtures and predicates are used unchanged; this module
only loads the snapshot, applies the per-task step limit and decodes episode tokens into
``(scene seed, initial state)`` pairs.

The suite yields one vector environment per task, keyed by the task's position in the task
table. Simulators are built lazily and only one is alive at a time, so fifteen tasks cost
the memory of one.
"""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

from . import episode_policy_seed

_CAMERAS = {"image": "agentview", "wrist_image": "robot0_eye_in_hand"}
_DEFAULT_TABLE = Path(__file__).with_name("liberox_15_tasks.yaml")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class TaskSpec:
    index: int
    tag: str
    task_id: str
    max_steps: int
    bddl_sha256: str
    init_sha256: str


def load_task_table(path: str | os.PathLike | None = None) -> list[TaskSpec]:
    """The fixed task list; positions in the file are the task ids used for seeding."""
    rows = yaml.safe_load(Path(path or _DEFAULT_TABLE).read_text())["tasks"]
    specs = [TaskSpec(index=i, **row) for i, row in enumerate(rows)]
    if len({s.tag for s in specs}) != len(specs):
        raise ValueError("task tags must be unique")
    return specs


def selected_tasks(specs: list[TaskSpec]) -> list[TaskSpec]:
    """Optionally restrict a run to some tasks (``LIBEROX_TASKS=1,11``, 1-based numbers).

    Task ids keep their positions in the full table, so a restricted run reproduces exactly
    the episodes of the same tasks in a full run.
    """
    raw = os.environ.get("LIBEROX_TASKS", "").strip()
    if not raw:
        return specs
    wanted = {int(part) - 1 for part in raw.split(",") if part.strip()}
    unknown = wanted - {s.index for s in specs}
    if unknown:
        raise ValueError(f"LIBEROX_TASKS names tasks outside 1..{len(specs)}: {sorted(n + 1 for n in unknown)}")
    return [s for s in specs if s.index in wanted]


def load_snapshot(root: Path, spec: TaskSpec):
    """Read one task snapshot and check it against the pinned hashes."""
    snapshot = root / spec.tag / "task_snapshot"
    manifest = json.loads((snapshot / "task.json").read_text())
    if manifest["task"]["task_id"] != spec.task_id:
        raise ValueError(f"{spec.tag}: snapshot holds {manifest['task']['task_id']}, expected {spec.task_id}")
    bddl = snapshot / manifest["files"]["bddl"]
    init = snapshot / manifest["files"]["init"]
    for path, expected in ((bddl, spec.bddl_sha256), (init, spec.init_sha256)):
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"{spec.tag}: {path.name} sha256 {actual}, expected {expected}")
    return manifest, bddl, init


class LiberoXTaskEnv(gym.Env):
    """One LIBERO-X task. Observation layout and stepping match ``Scene24Env``."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, root, spec: TaskSpec, width, height, seed_pair, slot):
        import torch

        manifest, self._bddl, init = load_snapshot(Path(root), spec)
        self.spec_row = spec
        self.task = self.task_description = manifest["task"]["goal_prompt"]
        self.states = torch.load(init, map_location="cpu", weights_only=True).numpy()
        self.seed_pair = seed_pair
        self._max_episode_steps = spec.max_steps
        self._camera_width = width
        self._camera_height = height
        self._slot = slot
        self.action_space = gym.spaces.Box(-1.0, 1.0, (7,), dtype=np.float32)
        rgb = gym.spaces.Box(0, 255, (height, width, 3), dtype=np.uint8)
        self.observation_space = gym.spaces.Dict({
            "pixels": gym.spaces.Dict({"image": rgb, "wrist_image": rgb}),
            "agent_pos": gym.spaces.Box(-np.inf, np.inf, (8,), dtype=np.float32),
        })
        self.sim = None
        self._last_obs = None

    def _ensure_sim(self):
        if self.sim is not None:
            return
        from libero.libero.envs import OffScreenRenderEnv

        self._slot.activate(self)
        self.sim = OffScreenRenderEnv(
            bddl_file_name=str(self._bddl),
            use_camera_obs=False, camera_heights=self._camera_height, camera_widths=self._camera_width,
            camera_names=tuple(_CAMERAS.values()),
            control_freq=20, horizon=self._max_episode_steps,
        )

    def release(self):
        if self.sim is not None:
            self.sim.close()
            self.sim = None

    def _observation(self, raw):
        from robosuite.utils.transform_utils import quat2axisangle

        self.camera_raw = {
            name: self.sim.sim.render(width=self._camera_width, height=self._camera_height, camera_name=camera)
            for name, camera in _CAMERAS.items()
        }
        state = np.concatenate((raw["robot0_eef_pos"], quat2axisangle(raw["robot0_eef_quat"]),
                                raw["robot0_gripper_qpos"])).astype(np.float32)
        self._last_obs = {
            "pixels": {name: np.ascontiguousarray(image[::-1]) for name, image in self.camera_raw.items()},
            "agent_pos": state,
        }
        return self._last_obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "init_index" in options:
            scene_seed, init = int(seed), int(options["init_index"])
        else:
            # A seedless reset is gymnasium's same-step autoreset after an episode ends; the
            # runner discards that observation, so any valid pair will do.
            scene_seed, init = self.seed_pair(seed)
        if not 0 <= init < len(self.states):
            raise ValueError(f"initial state {init} outside [0, {len(self.states)})")
        self._ensure_sim()
        self.sim.seed(scene_seed)
        self.sim.reset()
        raw = self.sim.set_init_state(self.states[init])
        episode_policy_seed.set(scene_seed)
        self.elapsed = 0
        return self._observation(raw), {"seed": scene_seed, "init_index": init, "is_success": False}

    def step(self, action):
        raw, _, done, _ = self.sim.step(np.asarray(action))
        # Refresh derived body and camera poses after the final physics substep.
        self.sim.sim.forward()
        self.elapsed += 1
        success = bool(done)
        return (self._observation(raw), float(success), success,
                self.elapsed >= self._max_episode_steps and not success, {"is_success": success})

    def render(self):
        return self._last_obs["pixels"]["image"]

    def close(self):
        self.release()


class _SingleSimSlot:
    """Keeps at most one simulator alive: building a new one closes the previous one."""

    def __init__(self):
        self.active = None

    def activate(self, env):
        if self.active is not None and self.active is not env:
            self.active.release()
        self.active = env


@dataclass(frozen=True)
class LiberoXConfig:
    type: str
    episode_length: int
    observation_height: int
    observation_width: int


def episode_seed_pair(cfg, token, task_index):
    """Decode a runner episode token into ``(scene seed, initial state)`` for one task.

    The upstream runners number episodes per suite: evaluation tokens are
    ``start_seed + task_id * episodes_per_task + k`` and collection tokens are
    ``seed + iteration * train_episodes + 1_000_000 + task_id * train_episodes + j``.
    Removing the task's own block gives the same scene seeds for every task:
    evaluation seed ``k // n_init`` with initial state ``k % n_init``, and collection
    seed ``train_seed_base + stride * round + j`` with initial state ``j % n_init``.
    """
    protocol = cfg.bc.extra["episode_protocol"]
    n_init = protocol["num_initial_states"]
    if token is None:
        return protocol["eval_seed_start"], 0
    per_task_train = cfg.self_improve.train_episodes_per_task
    first_train_token = protocol["upstream_train_seed_offset"] + cfg.seed
    if token >= first_train_token:
        within_suite = token - first_train_token - task_index * per_task_train
        iteration, within = divmod(within_suite, per_task_train)
        if iteration < 0:
            raise ValueError(f"collection token {token} does not belong to task {task_index}")
        round_number = protocol["first_collection_round"] + iteration
        seed = protocol["train_seed_base"] + protocol["train_round_stride"] * round_number + within
        return seed, within % n_init
    episode = token - cfg.eval.start_seed - task_index * cfg.eval.episodes_per_task
    if not 0 <= episode < cfg.eval.episodes_per_task:
        raise ValueError(f"evaluation token {token} does not belong to task {task_index}")
    seed, init = divmod(episode, n_init)
    return protocol["eval_seed_start"] + seed, init


class LiberoX15Suite:
    #: LeRobot adds its LIBERO observation step (image flip, state conversion) to any env
    #: config whose type contains "libero". These observations are already in policy layout,
    #: so the type must avoid that substring.
    ENV_TYPE = "tasks15_lx"

    @staticmethod
    def build_config(cfg, task):
        return LiberoXConfig(LiberoX15Suite.ENV_TYPE, cfg.benchmark.episode_length,
                             cfg.benchmark.observation_height, cfg.benchmark.observation_width)

    @staticmethod
    @contextmanager
    def open(cfg, env_cfg):
        root = os.environ["LIBEROX_TASK_RESOURCES"]
        specs = selected_tasks(load_task_table(os.environ.get("LIBEROX_TASK_TABLE")))
        slot = _SingleSimSlot()

        def factory(spec):
            def make():
                return LiberoXTaskEnv(root, spec, env_cfg.observation_width, env_cfg.observation_height,
                                      lambda token: episode_seed_pair(cfg, token, spec.index), slot)
            return make

        envs = {}
        try:
            for spec in specs:
                envs[spec.index] = gym.vector.SyncVectorEnv(
                    [factory(spec)], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
            yield envs
        finally:
            for env in envs.values():
                env.close()
