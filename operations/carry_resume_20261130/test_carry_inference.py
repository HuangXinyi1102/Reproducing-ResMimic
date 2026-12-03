"""Observation layout and actual checkpoint structure checks; no GPU simulation."""

from pathlib import Path
from types import SimpleNamespace
import json
import unittest

from carry_inference import observation_layout, policy_observations, build_residual_network, load_inference


class CarryInferenceLayout(unittest.TestCase):
    def setUp(self):
        self.env = SimpleNamespace(env=SimpleNamespace(
            n_mimic_obs=35, n_proprio=92, history_len=10, nonblind=True,
            n_future_obs=360, n_masked_priv_info=0, num_observations=1764))
        self.policy = {"n_obs_single": 127, "num_object_observations": 7,
                       "num_future_observations": 360}

    def test_recorded_object_field_need_not_exist_in_current_training_config(self):
        layout = observation_layout(self.env, self.policy)
        self.assertEqual(layout["history_end"], 1397)
        self.assertEqual(layout["future_start"], 1404)
        self.assertEqual(layout["policy_size"], 1757)

    def test_future_frames_are_not_shifted_by_the_object_pose(self):
        import torch
        layout = observation_layout(self.env, self.policy)
        current_history = torch.zeros(2, 1397)
        objects = torch.full((2, 7), -999.0)
        future = torch.arange(720.0).reshape(2, 360)
        routed = policy_observations(torch.cat((current_history, objects, future), dim=1), layout)
        torch.testing.assert_close(routed[:, 1397:], future)
        self.assertEqual(routed.shape, (2, 1757))

    def test_normalization_happens_at_original_indices_before_object_removal(self):
        import torch
        layout = observation_layout(self.env, self.policy)
        observations = torch.arange(1764.0).reshape(1, -1)
        normalized = observations + 10000
        routed = policy_observations(normalized, layout)
        self.assertEqual(routed[0, 1397].item(), normalized[0, 1404].item())

    def test_actual_final_checkpoint_matches_current_network_parameter_shapes(self):
        import torch
        root = Path(__file__).resolve().parents[2]
        run = root / "legged_gym/logs/resmimic_carry/carry_office_resume_20261130_165738"
        if not (run / "model_49999.pt").is_file():
            self.skipTest("Downloaded final checkpoint not present")
        provenance = json.loads((run / "resume_config.json").read_text())
        env = SimpleNamespace(env=SimpleNamespace(**provenance["env_cfg"]["env"]))
        # Meta tensors validate all parameter keys and dimensions without executing
        # the neural network on CPU or creating a CUDA context.
        state = torch.load(run / "model_49999.pt", map_location="meta", weights_only=False)
        with torch.device("meta"):
            model, layout = build_residual_network(env, provenance["train_cfg"]["policy"])
        model.load_state_dict(state["model_state_dict"], strict=True)
        self.assertEqual(state["model_state_dict"]["actor.actor_backbone.0.weight"].shape[1], 511)
        self.assertEqual(layout["policy_size"], 1757)
        self.assertEqual(tuple(state["normalizer"].get_shape()), (1764,))
        self.assertEqual(int(state["next_iteration"]), 50000)

    def test_complete_loader_accepts_the_real_torchscript_base(self):
        root = Path(__file__).resolve().parents[2]
        run = root / "legged_gym/logs/resmimic_carry/carry_office_resume_20261130_165738"
        if not (run / "model_49999.pt").is_file():
            self.skipTest("Downloaded final checkpoint not present")
        provenance = json.loads((run / "resume_config.json").read_text())
        env = SimpleNamespace(env=SimpleNamespace(**provenance["env_cfg"]["env"]))
        policy = dict(provenance["train_cfg"]["policy"])
        policy["base_policy_path"] = str(root / "legged_gym/assets/checkpoints/base_policy.pt")
        # Exercise deserialization and every loader API, without running a neural
        # network forward pass or creating a simulator.
        inference = load_inference(env, policy, run / "model_49999.pt", device="cpu")
        self.assertFalse(inference.base.training)
        self.assertFalse(inference.model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in inference.base.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in inference.model.parameters()))
        self.assertEqual(inference.next_iteration, 50000)
        self.assertEqual(tuple(inference.normalizer.get_shape()), (1764,))


if __name__ == "__main__":
    unittest.main()
