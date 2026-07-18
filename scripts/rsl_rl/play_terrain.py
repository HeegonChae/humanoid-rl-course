# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play with the same checkpoint on different terrains (flat / slope / rough).

Same as play.py but allows --terrain flat|slope|rough to evaluate the policy
on flat, sloped, or rough terrain without changing the task or checkpoint.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import importlib
from importlib.metadata import version

from isaaclab.app import AppLauncher

# local imports
import cli_args  # noqa: F401

parser = argparse.ArgumentParser(
    description="Play RSL-RL checkpoint on flat, slope, or rough terrain."
)
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None, help="Task name (e.g. Unitree-G1-29dof-Velocity).")
parser.add_argument(
    "--terrain",
    type=str,
    default="flat",
    choices=("flat", "slope", "rough"),
    help="Terrain for play: flat (default), slope, or rough.",
)
parser.add_argument("--use_pretrained_checkpoint", action="store_true", default=False)
parser.add_argument("--real-time", action="store_true", default=False)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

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
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg

# Ground colors per terrain: slope=greenish, rough=brownish (RGB 0–1)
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


def _apply_terrain_preset(env_cfg, task_name: str, terrain: str):
    """Override env_cfg.scene.terrain with slope or rough preset and matching visual material."""
    if terrain == "flat":
        return
    spec = gym.spec(task_name)
    entry_point = spec.kwargs.get("play_env_cfg_entry_point")
    if not entry_point:
        return
    module_path = entry_point.split(":")[0]
    try:
        cfg_module = importlib.import_module(module_path)
    except ModuleNotFoundError:
        print(f"[WARN] Could not load config module {module_path}, keeping default terrain.")
        return
    presets = getattr(cfg_module, "PLAY_TERRAIN_PRESETS", None)
    if presets is None or terrain not in presets or presets[terrain] is None:
        return
    preset = presets[terrain]
    env_cfg.scene.terrain.terrain_generator = preset
    env_cfg.scene.terrain.max_init_terrain_level = preset.num_rows - 1
    # Different ground color per terrain type
    if terrain in _TERRAIN_VISUAL_MATERIALS:
        env_cfg.scene.terrain.visual_material = _TERRAIN_VISUAL_MATERIALS[terrain]
    print(f"[INFO] Using terrain preset: {terrain}")


def main():
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    _apply_terrain_preset(env_cfg, args_cli.task, args_cli.terrain)

    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", f"play_{args_cli.terrain}"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during play.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    if not hasattr(agent_cfg, "class_name") or agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        from rsl_rl.runners import DistillationRunner

        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    policy = runner.get_inference_policy(device=env.unwrapped.device)

    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic

    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()
    timestep = 0

    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
