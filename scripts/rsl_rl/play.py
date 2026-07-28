# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained RSL-RL policy with course experiment toggles.

Supports A/B demos from a single baseline checkpoint:

* ``--mask_upper_body``  : zero arm/waist actions (leg-only simulation)
* ``--push_robots``      : enable periodic torso disturbance pushes
* ``--terrain``          : evaluate on flat / slope / rough terrain
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import copy
import importlib
import re
from importlib.metadata import version

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RL agent with RSL-RL (course experiment options).")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument(
    "--task",
    type=str,
    default="Unitree-G1-29dof-Velocity",
    help="Name of the task. Defaults to Unitree-G1-29dof-Velocity.",
)
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
# Course experiment options
parser.add_argument(
    "--mask_upper_body",
    action="store_true",
    default=False,
    help="Zero upper-body (waist/arm/wrist) actions to simulate leg-only control.",
)
parser.add_argument(
    "--push_robots",
    action="store_true",
    default=False,
    help="Enable periodic push disturbances with red-arrow visualization.",
)
parser.add_argument(
    "--terrain",
    "--terrain_type",
    type=str,
    default="flat",
    choices=("flat", "slope", "rough"),
    dest="terrain",
    help="Play terrain preset: flat (default), slope, or rough.",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch

import isaaclab.sim as sim_utils
from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.tasks.locomotion.mdp import events as mdp_events
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg

# Upper-body joint name patterns for G1 29DoF (waist + arms + wrists)
_UPPER_BODY_JOINT_PATTERNS = (
    r"waist_.*",
    r".*_shoulder_.*",
    r".*_elbow_.*",
    r".*_wrist_.*",
)

# Ground colors per terrain for visual distinction during demos
_TERRAIN_VISUAL_MATERIALS = {
    "slope": sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.25, 0.45, 0.25),
        roughness=0.6,
        metallic=0.0,
    ),
    "rough": sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.4, 0.28, 0.18),
        roughness=0.8,
        metallic=0.0,
    ),
}


def _get_published_pretrained_checkpoint(workflow: str, task_name: str) -> str | None:
    """Resolve pretrained checkpoint path across Isaac Lab versions."""
    for module in ("isaaclab.utils.pretrained_checkpoint", "isaaclab_rl.utils.pretrained_checkpoint"):
        try:
            pretrained_mod = importlib.import_module(module)
        except ModuleNotFoundError:
            continue
        return pretrained_mod.get_published_pretrained_checkpoint(workflow, task_name)

    print(
        "[ERROR] Pretrained checkpoint support is unavailable in this Isaac Lab install. "
        "Use the bundled checkpoint under logs/ (omit --use_pretrained_checkpoint)."
    )
    return None


def _apply_terrain_preset(env_cfg, task_name: str, terrain: str) -> None:
    """Override env_cfg.scene.terrain with slope or rough play preset."""
    if terrain == "flat":
        return
    spec = gym.spec(task_name)
    entry_point = spec.kwargs.get("play_env_cfg_entry_point")
    if not entry_point:
        print(f"[WARN] Task '{task_name}' has no play_env_cfg_entry_point; keeping default terrain.")
        return
    module_path = entry_point.split(":")[0]
    try:
        cfg_module = importlib.import_module(module_path)
    except ModuleNotFoundError:
        print(f"[WARN] Could not load config module {module_path}, keeping default terrain.")
        return
    presets = getattr(cfg_module, "PLAY_TERRAIN_PRESETS", None)
    if presets is None or terrain not in presets or presets[terrain] is None:
        print(f"[WARN] No play terrain preset '{terrain}' for task '{task_name}'.")
        return
    preset = copy.deepcopy(presets[terrain])
    # Enough tiles for unique env columns; keep all difficulty rows for diversity.
    n_envs = env_cfg.scene.num_envs
    preset.num_cols = max(preset.num_cols, n_envs)
    preset.num_rows = max(preset.num_rows, 4)
    env_cfg.scene.terrain.terrain_type = "generator"
    env_cfg.scene.terrain.terrain_generator = preset
    env_cfg.scene.terrain.max_init_terrain_level = preset.num_rows - 1
    if terrain in _TERRAIN_VISUAL_MATERIALS:
        env_cfg.scene.terrain.visual_material = _TERRAIN_VISUAL_MATERIALS[terrain]
    # Pull camera back so the varied field is visible; keep mouse orbit free.
    env_cfg.viewer.eye = (22.0, 22.0, 14.0)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
    env_cfg.viewer.origin_type = "world"
    print(f"[INFO] Using terrain preset: {terrain} ({preset.num_rows}x{preset.num_cols} tiles, mixed difficulty)")


def _configure_push_robots(env_cfg, enable: bool) -> None:
    """Enable or disable interval push events for play demos."""
    if not hasattr(env_cfg, "events") or not hasattr(env_cfg.events, "push_robot"):
        if enable:
            print("[WARN] Env cfg has no push_robot event; --push_robots ignored.")
        return
    if enable:
        # Stronger / more frequent pushes so redundancy recovery is easy to see in class
        env_cfg.events.push_robot.func = mdp_events.push_by_setting_velocity_vis
        env_cfg.events.push_robot.interval_range_s = (2.0, 3.5)
        env_cfg.events.push_robot.params = {
            # Near-fall but usually recoverable for the trained whole-body policy.
            "velocity_range": {"x": (-1.5, 1.5), "y": (-1.5, 1.5)},
            "vis_duration_s": 2.0,
            "min_horizontal_speed": 1.2,
        }
        print("[INFO] Push robots enabled (interval 2–3.5 s, |v_xy| ≥ 1.2 m/s, red arrow ~2 s).")
    else:
        env_cfg.events.push_robot = None
        print("[INFO] Push robots disabled.")


def _get_isaac_env(env):
    """Unwrap gym / rsl-rl wrappers until the Isaac ManagerBased env is reached."""
    base = env
    while True:
        if hasattr(base, "action_manager"):
            return base
        if not hasattr(base, "unwrapped") or base.unwrapped is base:
            break
        base = base.unwrapped
    raise RuntimeError("Could not find Isaac Lab env with action_manager.")


def _resolve_upper_body_action_ids(env) -> list[int]:
    """Return action-vector indices corresponding to upper-body joints."""
    isaac_env = _get_isaac_env(env)
    # Term name matches ActionsCfg field in velocity_env_cfg.ActionsCfg
    action_term = isaac_env.action_manager.get_term("JointPositionAction")
    joint_names = list(action_term._joint_names)
    compiled = [re.compile(p) for p in _UPPER_BODY_JOINT_PATTERNS]
    ids = [i for i, name in enumerate(joint_names) if any(p.fullmatch(name) for p in compiled)]
    matched = [joint_names[i] for i in ids]
    print(f"[INFO] Masking {len(ids)} upper-body joints: {matched}")
    return ids


def _mask_upper_body_actions(actions: torch.Tensor, upper_body_ids: list[int]) -> torch.Tensor:
    """Zero upper-body actions (holds default pose when use_default_offset=True)."""
    if upper_body_ids:
        actions = actions.clone()
        actions[:, upper_body_ids] = 0.0
    return actions


def main():
    """Play with RSL-RL agent."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    _apply_terrain_preset(env_cfg, args_cli.task, args_cli.terrain)
    _configure_push_robots(env_cfg, args_cli.push_robots)

    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = _get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # Help locate robots in the Stage / viewport (not under /World/Robot).
    try:
        robot = env.unwrapped.scene["robot"]
        origins = env.unwrapped.scene.env_origins.detach().cpu()
        root = robot.data.root_pos_w[0].detach().cpu().tolist()
        print(f"[INFO] num_envs={env.unwrapped.num_envs}, env_spacing≈"
              f"{float((origins[1] - origins[0]).norm()):.1f} m (env0→env1)")
        print(f"[INFO] Robot prims: /World/envs/env_*/Robot")
        print(f"[INFO] Robot[0] root position (world): {[round(v, 3) for v in root]}")
        print("[INFO] If Stage looks empty, expand World → envs → env_0, or rerun with --disable_fabric")
    except Exception as exc:
        print(f"[WARN] Could not read robot pose after env create: {exc}")

    # wrap for video recording
    if args_cli.video:
        tag = args_cli.terrain
        if args_cli.mask_upper_body:
            tag += "_leg_only"
        if args_cli.push_robots:
            tag += "_push"
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", f"play_{tag}"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during play.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if not hasattr(agent_cfg, "class_name") or agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        from rsl_rl.runners import DistillationRunner

        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    upper_body_ids: list[int] = []
    if args_cli.mask_upper_body:
        upper_body_ids = _resolve_upper_body_action_ids(env)

    dt = env.unwrapped.step_dt

    # reset environment
    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            if upper_body_ids:
                actions = _mask_upper_body_actions(actions, upper_body_ids)
            # env stepping
            obs, _, _, _ = env.step(actions)
        # Keep push arrows following the robots for a few seconds after each impulse.
        if args_cli.push_robots:
            mdp_events.update_push_visuals(_get_isaac_env(env))
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
