"""Local viewer for the completed office carry run; never starts training."""

import argparse
import copy
import json
import os
from pathlib import Path
import sys

from asset_checks import configure_carry_scene, check_carry_assets, check_loaded_carry_asset, check_carry_scene
from carry_inference import load_inference, inference_actions

ROOT = Path(__file__).resolve().parents[2]
OFFICE_ROOT = "/home/oneg-server-001/projects/ResMimic"
RUN = ROOT / "legged_gym/logs/resmimic_carry/carry_office_resume_20261130_165738"
RUNTIME_CONFIG_FIELDS = {
    "domain_rand.gravity_rand_interval",
    "domain_rand.push_interval",
    "domain_rand.push_end_effector_interval",
}


def local_paths(value):
    if isinstance(value, str) and (value == OFFICE_ROOT or value.startswith(OFFICE_ROOT + "/")):
        return str(ROOT) + value[len(OFFICE_ROOT):]
    if isinstance(value, list):
        return [local_paths(item) for item in value]
    if isinstance(value, dict):
        return {key: local_paths(item) for key, item in value.items()}
    return value


def restore_config(target, values, prefix=""):
    """Restore nested config instances without replacing their sections with dicts."""
    for name, value in values.items():
        if name.startswith("_"):
            continue
        # Saved after simulation initialization; _parse_cfg recomputes these from
        # the corresponding *_s settings and the local control timestep.
        if prefix + name in RUNTIME_CONFIG_FIELDS:
            continue
        if not hasattr(target, name):
            raise RuntimeError("Local code lacks saved configuration field: {}{}".format(prefix, name))
        current = getattr(target, name)
        if callable(current):
            continue
        if isinstance(value, dict) and hasattr(current, "__dict__"):
            restore_config(current, value, prefix + name + ".")
        else:
            setattr(target, name, local_paths(value))


def configure_viewer_gpu_buffers(env_cfg):
    """Size GPU contact storage for one scene rather than the 4096-env run."""
    physx = env_cfg.sim.physx
    physx.max_gpu_contact_pairs = min(int(physx.max_gpu_contact_pairs), 2 ** 18)
    physx.default_buffer_size_multiplier = min(float(physx.default_buffer_size_multiplier), 1.0)
    # Keep the GPU PhysX default. Forcing a subscene can crash prepare_sim.
    physx.num_subscenes = 0
    return {
        "max_gpu_contact_pairs": physx.max_gpu_contact_pairs,
        "default_buffer_size_multiplier": physx.default_buffer_size_multiplier,
        "num_subscenes": physx.num_subscenes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=RUN / "model_49999.pt")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, default=0, help="0 loops until viewer closes; headless defaults to 500")
    options = parser.parse_args()
    if options.steps < 0:
        raise SystemExit("--steps must be nonnegative")
    checkpoint = options.checkpoint.resolve()
    if not checkpoint.is_file():
        raise SystemExit("Download the office checkpoint first: {}".format(checkpoint))
    config_file = checkpoint.parent / "resume_config.json"
    audit_file = checkpoint.parent / "asset_audit.json"
    provenance = json.loads(config_file.read_text())
    source_audit = json.loads(audit_file.read_text())
    source_scene = provenance["env_cfg"]["env"]
    if source_scene["object_urdf_file"] != "box/box.urdf" or source_scene["num_actors"] != 3:
        raise RuntimeError("Downloaded run configuration is not the carry box scene.")
    if source_audit.get("actual_object_body_names") != ["box_link"]:
        raise RuntimeError("Downloaded physical asset audit does not confirm box_link.")
    if not options.headless and not os.environ.get("DISPLAY"):
        raise SystemExit("Open this command in the local desktop terminal so the viewer can use DISPLAY.")

    import isaacgym  # Required before torch.
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Local GPU playback requires an accessible NVIDIA driver; no CPU fallback is used.")
    print("LOCAL_CARRY_DEVICE cuda:0 {}".format(torch.cuda.get_device_name(0)), flush=True)
    from legged_gym import LEGGED_GYM_ROOT_DIR
    from legged_gym.envs import task_registry
    from legged_gym.envs.g1.g1_hoi import G1HOI
    from legged_gym.gym_utils import get_args

    class VerifiedCarryViewer(G1HOI):
        def _load_object_asset(self):
            self.carry_asset_audit = check_carry_assets(self.cfg, LEGGED_GYM_ROOT_DIR)
            super()._load_object_asset()
            self.carry_asset_audit.update(check_loaded_carry_asset(self.gym, self.target_asset))

    arguments = [sys.argv[0], "--task", "g1_hoi", "--device", "cuda:0", "--num_envs", "1",
                 "--teacher_exptid", "None", "--wandb_entity", "local", "--no_wandb"]
    if options.headless:
        arguments.append("--headless")
    sys.argv = arguments
    args = get_args()
    env_cfg, train_cfg = task_registry.get_cfgs("g1_hoi")
    env_cfg, train_cfg = copy.deepcopy(env_cfg), copy.deepcopy(train_cfg)
    restore_config(env_cfg, provenance["env_cfg"])
    # The saved office policy uses the original full observation without object references.
    env_cfg.env.future_object_obs_per_step = 0
    env_cfg.env.history_object_obs_per_step = 0
    configure_carry_scene(env_cfg, LEGGED_GYM_ROOT_DIR)
    check_carry_assets(env_cfg, LEGGED_GYM_ROOT_DIR)
    env_cfg.env.num_envs = 1
    env_cfg.env.debug_viz = not options.headless
    env_cfg.env.rand_reset = False
    env_cfg.env.randomize_start_pos = False
    env_cfg.env.randomize_start_yaw = False
    env_cfg.noise.add_noise = False
    for name in dir(env_cfg.domain_rand):
        if name.startswith("randomize_") and isinstance(getattr(env_cfg.domain_rand, name), bool):
            setattr(env_cfg.domain_rand, name, False)
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.push_end_effector = False
    env_cfg.domain_rand.action_delay = False
    env_cfg.motion.motion_curriculum = False
    gpu_buffers = configure_viewer_gpu_buffers(env_cfg)
    print("LOCAL_CARRY_GPU_BUFFERS {}".format(json.dumps(gpu_buffers)), flush=True)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    print("LOCAL_CARRY_VRAM_BEFORE_PHYSX free_mib={} total_mib={}".format(
        free_bytes // (1024 ** 2), total_bytes // (1024 ** 2)), flush=True)
    # Build inference directly from the saved policy dictionary; the current local
    # training configuration need not declare the same optional policy fields.
    inference = load_inference(env_cfg, local_paths(provenance["train_cfg"]["policy"]),
                               checkpoint, device="cuda:0")
    print("LOCAL_CARRY_POLICY_LOADED next_iteration={} layout={}".format(
        inference.next_iteration, json.dumps(inference.layout)), flush=True)
    # Keep the saved future-frame masking settings and training termination rules.
    task_registry.register("g1_hoi_carry_local_viewer", VerifiedCarryViewer, env_cfg, train_cfg)
    args.task = "g1_hoi_carry_local_viewer"
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=env_cfg)
    try:
        env.carry_asset_audit.update(check_carry_scene(env))
        print("LOCAL_CARRY_SCENE_VERIFIED {}".format(json.dumps(env.carry_asset_audit)), flush=True)
        next_iteration = inference.next_iteration
        env.global_counter = next_iteration * int(provenance["train_cfg"]["runner"]["num_steps_per_env"])
        env.total_env_steps_counter = env.global_counter
        env.enable_viewer_sync = True
        limit = options.steps or (500 if options.headless else 0)
        print("LOCAL_CARRY_VIEWER_READY checkpoint={} next_iteration={} num_envs=1".format(
            checkpoint.name, next_iteration), flush=True)
        print("Box: 4 kg; Esc closes the viewer; F toggles free camera; V toggles frame sync.", flush=True)
        steps = 0
        episodes = 0
        with torch.inference_mode():
            obs, _ = env.reset()
            while not limit or steps < limit:
                if env.viewer and env.gym.query_viewer_has_closed(env.viewer):
                    break
                actions = inference_actions(inference, obs)
                if not torch.isfinite(actions).all():
                    raise FloatingPointError("Non-finite policy action")
                obs, _, _, dones, _ = env.step(actions)
                steps += 1
                if bool(dones[0]):
                    episodes += 1
                    print("Replay episode {} ended; the environment reset automatically.".format(episodes), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if env.viewer:
            env.gym.destroy_viewer(env.viewer)
        env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
