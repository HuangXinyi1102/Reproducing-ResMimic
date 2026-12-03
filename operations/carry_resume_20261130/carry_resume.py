"""Resume the transferred carry checkpoint without changing shared task defaults."""

import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from asset_checks import configure_carry_scene, check_carry_assets, check_loaded_carry_asset, check_carry_scene

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "legged_gym/logs/resmimic_carry/carry_box_gpu3_20261125/model_39000.pt"


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--target-iteration", type=int, default=50000)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validate-checkpoint", action="store_true")
    return parser.parse_args()


def main():
    options = parse_options()
    if options.num_envs < 1 or options.target_iteration < 1:
        raise SystemExit("Environment count and target iteration must be positive.")
    checkpoint = options.checkpoint.resolve()
    if not checkpoint.is_file():
        raise SystemExit("Missing carry checkpoint: {}".format(checkpoint))

    # Isaac Gym requires this import order. No simulator is created in CPU validation.
    import isaacgym
    import torch
    import wandb
    from types import SimpleNamespace
    from legged_gym import LEGGED_GYM_ROOT_DIR
    from legged_gym.envs import task_registry
    from legged_gym.envs.g1.g1_hoi import G1HOI
    from legged_gym.gym_utils import get_args
    from legged_gym.gym_utils.helpers import class_to_dict
    from rsl_rl.runners.on_policy_dagger_runner import OnPolicyDaggerRunner

    class VerifiedCarryEnv(G1HOI):
        def _load_object_asset(self):
            self.carry_asset_audit = check_carry_assets(self.cfg, LEGGED_GYM_ROOT_DIR)
            super()._load_object_asset()
            self.carry_asset_audit.update(check_loaded_carry_asset(self.gym, self.target_asset))
            print("CARRY_PHYSICS_ASSET_VERIFIED {}".format(
                json.dumps(self.carry_asset_audit, sort_keys=True)), flush=True)

    class CarryResumeRunner(OnPolicyDaggerRunner):
        def load(self, path, load_optimizer=True):
            state = torch.load(path, map_location=self.device, weights_only=False)
            self.alg.actor_critic.load_state_dict(state["model_state_dict"], strict=True)
            if self.normalize_obs:
                self.normalizer = state["normalizer"]
                self.critic_normalizer = state["critic_normalizer"]
            if load_optimizer:
                self.alg.optimizer.load_state_dict(state["optimizer_state_dict"])
                self.alg.learning_rate = float(self.alg.optimizer.param_groups[0]["lr"])
            # The source checkpoint explicitly records 39001, despite its 39000 filename.
            self.current_learning_iteration = int(state.get("next_iteration", state["iter"]))
            self.next_iteration = self.current_learning_iteration
            self.alg.counter = int(state.get("algorithm_counter", self.next_iteration))
            self.env.global_counter = self.next_iteration * self.num_steps_per_env
            self.env.total_env_steps_counter = self.env.global_counter
            self.tot_timesteps = int(state.get("total_timesteps", 0))
            self.tot_time = float(state.get("total_training_time", 0.0))
            print("RESUMED next_iteration={} learning_rate={} optimizer_states={}".format(
                self.next_iteration, self.alg.learning_rate, len(self.alg.optimizer.state)), flush=True)
            return state.get("infos")

        def log(self, values, width=80, pad=35):
            for key in ["mean_value_loss", "mean_surrogate_loss"]:
                if not math.isfinite(float(values[key])):
                    raise FloatingPointError("Non-finite training loss: {}".format(key))
            self.next_iteration = int(values["it"]) + 1
            super().log(values, width=width, pad=pad)

        def save(self, path, infos=None):
            # The inherited loop leaves current_learning_iteration at its starting value.
            # Use the actual completed update index for interval and final checkpoints.
            target = Path(path).with_name("model_{}.pt".format(self.next_iteration - 1))
            state = {
                "model_state_dict": self.alg.actor_critic.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "iter": self.next_iteration,
                "next_iteration": self.next_iteration,
                "algorithm_counter": self.alg.counter,
                "total_timesteps": self.tot_timesteps,
                "total_training_time": self.tot_time,
                "infos": infos,
            }
            if self.normalize_obs:
                state.update(normalizer=self.normalizer, critic_normalizer=self.critic_normalizer)
            temporary = target.with_suffix(".pt.partial")
            torch.save(state, temporary)
            os.replace(temporary, target)
            print("CHECKPOINT_SAVED {} next_iteration={}".format(target, self.next_iteration), flush=True)

    device = "cpu" if options.validate_checkpoint else "cuda:0"
    count = 32 if options.smoke or options.validate_checkpoint else options.num_envs
    # Pass only known simulator arguments to the project's parser.
    sys.argv = [sys.argv[0], "--task", "g1_hoi", "--device", device, "--headless",
                "--num_envs", str(count), "--teacher_exptid", "None", "--no_wandb",
                "--wandb_entity", "local"]
    args = get_args()
    env_cfg, train_cfg = task_registry.get_cfgs("g1_hoi")
    env_cfg, train_cfg = copy.deepcopy(env_cfg), copy.deepcopy(train_cfg)
    configure_carry_scene(env_cfg, LEGGED_GYM_ROOT_DIR)
    asset_audit = check_carry_assets(env_cfg, LEGGED_GYM_ROOT_DIR)
    print("CARRY_ASSET_FILES_VERIFIED {}".format(json.dumps(asset_audit, sort_keys=True)), flush=True)
    env_cfg.env.num_envs = count
    train_cfg.runner.teacher_experiment_name = "None"
    train_cfg.runner.save_to_wandb = False
    train_cfg.runner.resume = False
    train_cfg.runner.save_interval = 100
    # Retain training termination, randomization and masking defaults. The replay
    # helper's relaxed termination conditions are deliberately not used for training.

    if options.validate_checkpoint:
        env = SimpleNamespace(cfg=env_cfg, num_obs=env_cfg.env.num_observations,
                              num_privileged_obs=env_cfg.env.num_privileged_obs,
                              num_actions=env_cfg.env.num_actions, num_envs=count,
                              obs_buf=torch.zeros(count, env_cfg.env.num_observations))
        runner = CarryResumeRunner(env, class_to_dict(train_cfg), log_dir=None, device="cpu")
        runner.load(checkpoint)
        with torch.inference_mode():
            actions = runner.alg.actor_critic.act_inference(runner.normalizer.normalize(env.obs_buf))
            assert actions.shape == (count, env.num_actions)
            assert torch.isfinite(actions).all(), "Non-finite restored policy output"
            assert runner.alg.optimizer.state, "Optimizer state was not restored"
        with tempfile.TemporaryDirectory(prefix="carry-checkpoint-") as directory:
            runner.save(Path(directory) / "model_0.pt")
            restored = torch.load(Path(directory) / "model_{}.pt".format(runner.next_iteration - 1),
                                  map_location="cpu", weights_only=False)
            assert restored["next_iteration"] == runner.next_iteration
            assert restored["optimizer_state_dict"]["param_groups"][0]["lr"] == runner.alg.learning_rate
            assert torch.equal(restored["normalizer"].get_mean(), runner.normalizer.get_mean())
        print("CHECKPOINT_VALIDATION_PASSED", flush=True)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access the NVIDIA GPU.")
    default_name = "carry_office_{}{}".format(
        "smoke_" if options.smoke else "resume_", datetime.now().strftime("%Y%m%d_%H%M%S"))
    output = (options.output or ROOT / "legged_gym/logs/resmimic_carry" / default_name).resolve()
    if output.exists():
        raise RuntimeError("Refusing an existing output directory: {}".format(output))
    output.mkdir(parents=True)
    wandb.init(project="resmimic", name=output.name, mode="disabled", dir=str(output))
    task_registry.register("g1_hoi_carry_office", VerifiedCarryEnv, env_cfg, train_cfg)
    args.task = "g1_hoi_carry_office"
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=env_cfg)
    try:
        env.carry_asset_audit.update(check_carry_scene(env))
        (output / "asset_audit.json").write_text(json.dumps(env.carry_asset_audit, indent=2) + "\n")
        print("CARRY_SCENE_VERIFIED {}".format(json.dumps(env.carry_asset_audit, sort_keys=True)), flush=True)
        runner = CarryResumeRunner(env, class_to_dict(train_cfg), log_dir=str(output), device=device)
        runner.load(checkpoint)
        start = runner.next_iteration
        target = start + 3 if options.smoke else options.target_iteration
        if target <= start:
            raise RuntimeError("Target {} must exceed checkpoint progress {}.".format(target, start))
        provenance = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_checkpoint": str(checkpoint), "next_iteration": start,
            "target_iteration_exclusive": target, "additional_updates": target - start,
            "num_envs": count, "smoke": options.smoke,
            "configuration_basis": "Current project training defaults with carry/box/3-actor scene overrides; original full lab config not embedded in source checkpoint.",
            "asset_audit": env.carry_asset_audit,
            "env_cfg": class_to_dict(env_cfg), "train_cfg": class_to_dict(train_cfg),
        }
        (output / "resume_config.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n")
        print("CARRY_TRAINING_START next_iteration={} target={} updates={} output={}".format(
            start, target, target - start, output), flush=True)
        runner.learn(num_learning_iterations=target - start, init_at_random_ep_len=True)
        if runner.next_iteration != target:
            raise RuntimeError("Unexpected final progress: {} != {}".format(runner.next_iteration, target))
        print("CARRY_SMOKE_PASSED" if options.smoke else "CARRY_TRAINING_FINISHED", flush=True)
    finally:
        env.gym.destroy_sim(env.sim)
        wandb.finish()


if __name__ == "__main__":
    main()
