"""Course demo events (push with red-arrow visualization)."""

from __future__ import annotations

import time

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import RED_ARROW_X_MARKER_CFG


def push_by_setting_velocity_vis(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    vis_duration_s: float = 2.5,
    min_horizontal_speed: float = 0.0,
):
    """Push robots by setting root velocity, and show a red arrow for a few seconds.

    The arrow is drawn immediately and kept alive by :func:`update_push_visuals`
    (called each play step).

    Args:
        min_horizontal_speed: If > 0, horizontal impulse is rescaled up to at least this
            speed (m/s) so demo pushes stay dramatic instead of near-zero samples.
    """
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    vel_w = asset.data.root_vel_w[env_ids].clone()
    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    delta = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], vel_w.shape, device=asset.device)

    if min_horizontal_speed > 0.0:
        xy = delta[:, :2]
        speed = torch.linalg.norm(xy, dim=1, keepdim=True).clamp(min=1.0e-3)
        # Boost weak samples up to the demo minimum; leave already-strong pushes as-is.
        boost = (min_horizontal_speed / speed).clamp(min=1.0)
        delta[:, :2] = xy * boost

    asset.write_root_velocity_to_sim(vel_w + delta, env_ids=env_ids)

    _ensure_push_visualizer(env, asset_cfg.name)
    state = env._push_vis_state
    # Keep timers on CPU to avoid device / wall-clock mismatches.
    env_ids_cpu = env_ids.detach().cpu()
    state["expiry"][env_ids_cpu] = time.time() + vis_duration_s
    state["delta_xy"][env_ids_cpu] = delta[:, :2].detach().cpu()

    # Draw once immediately so the impulse is visible even before the next play tick.
    update_push_visuals(env)
    mean_speed = float(torch.linalg.norm(delta[:, :2], dim=1).mean().item())
    print(
        f"[INFO] Push applied to {len(env_ids)} env(s) "
        f"(mean |v_xy|≈{mean_speed:.2f} m/s) — red arrow for {vis_duration_s:.1f}s"
    )


def update_push_visuals(env: ManagerBasedEnv | None) -> None:
    """Refresh / hide red push arrows. Call once per play step."""
    if env is None or not hasattr(env, "_push_vis_state"):
        return

    state = env._push_vis_state
    asset: RigidObject | Articulation = env.scene[state["asset_name"]]
    if not asset.is_initialized:
        return

    now = time.time()
    active = state["expiry"] > now
    if not torch.any(active):
        state["visualizer"].set_visibility(False)
        return

    env_ids = active.nonzero(as_tuple=False).flatten()
    delta_xy = state["delta_xy"][env_ids].to(device=asset.device)
    base_pos_w = asset.data.root_pos_w[env_ids].clone()
    # Float above the torso so it is hard to miss in demos.
    base_pos_w[:, 2] += 1.2

    default_scale = state["visualizer"].cfg.markers["arrow"].scale
    arrow_scale = torch.tensor(default_scale, device=asset.device).repeat(len(env_ids), 1)
    speed = torch.linalg.norm(delta_xy, dim=1).clamp(min=0.35)
    # Large exaggerated arrow for classroom visibility.
    arrow_scale[:, 0] *= speed * 6.0
    arrow_scale[:, 1] *= 2.0
    arrow_scale[:, 2] *= 2.0

    heading = torch.atan2(delta_xy[:, 1], delta_xy[:, 0])
    zeros = torch.zeros_like(heading)
    arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading)

    state["visualizer"].set_visibility(True)
    state["visualizer"].visualize(base_pos_w, arrow_quat, arrow_scale)


def _ensure_push_visualizer(env: ManagerBasedEnv, asset_name: str) -> None:
    """Create red-arrow markers once per env instance."""
    if hasattr(env, "_push_vis_state"):
        return

    marker_cfg = RED_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/PushImpulse")
    # Thick, long default — further scaled by impulse magnitude in update_push_visuals.
    marker_cfg.markers["arrow"].scale = (2.0, 0.25, 0.25)
    visualizer = VisualizationMarkers(marker_cfg)
    visualizer.set_visibility(True)

    state = {
        "asset_name": asset_name,
        "visualizer": visualizer,
        "expiry": torch.zeros(env.num_envs, dtype=torch.float64),
        "delta_xy": torch.zeros(env.num_envs, 2, dtype=torch.float32),
    }
    env._push_vis_state = state
