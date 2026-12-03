import unittest

import torch

from rsl_rl.modules.actor_critic_future import ActorCriticFuture


class ActorFutureObservationLayoutTest(unittest.TestCase):
    def test_object_pose_and_future_frames_keep_their_columns(self):
        policy = ActorCriticFuture(
            num_observations=1764,
            num_critic_observations=1734,
            num_motion_observations=35,
            num_motion_steps=1,
            num_priop_observations=92,
            num_history_steps=10,
            num_actions=29,
            num_object_observations=7,
            num_future_steps=10,
        ).eval()
        actor = policy.actor
        inputs = {}

        def capture_future(_module, args):
            inputs["future"] = args[0]

        def capture_backbone(_module, args):
            inputs["backbone"] = args[0]

        actor.future_encoder.register_forward_pre_hook(capture_future)
        actor.actor_backbone.register_forward_pre_hook(capture_backbone)
        observations = torch.arange(1764, dtype=torch.float32).unsqueeze(0)

        with torch.inference_mode():
            actions = policy.act_inference(observations)

        self.assertEqual(actions.shape, (1, 29))
        self.assertEqual(inputs["backbone"].shape, (1, 518))
        torch.testing.assert_close(inputs["future"], observations[:, 1404:1764].reshape(1, 10, 36))
        torch.testing.assert_close(inputs["backbone"][:, -7:], observations[:, 1397:1404])

    def test_robot_and_object_references_join_at_the_same_future_step(self):
        policy = ActorCriticFuture(
            num_observations=1894,
            num_critic_observations=1734,
            num_motion_observations=35,
            num_motion_steps=1,
            num_priop_observations=92,
            num_history_steps=10,
            num_actions=29,
            num_object_observations=7,
            future_object_obs_per_step=13,
        ).eval()
        inputs = {}

        def capture_encoder(_module, args):
            inputs["encoder"] = args[0]

        encoder_input = policy.actor.future_encoder.encoder[0]
        encoder_input.register_forward_pre_hook(capture_encoder)
        observations = torch.arange(2 * 1894, dtype=torch.float32).reshape(2, 1894)
        robot = observations[:, 1404:1764].reshape(2, 10, 36)
        object_motion = observations[:, 1764:1894].reshape(2, 10, 13)

        with torch.inference_mode():
            actions = policy.act_inference(observations)

        self.assertEqual(actions.shape, (2, 29))
        self.assertEqual(encoder_input.in_features, 480)
        torch.testing.assert_close(inputs["encoder"].reshape(2, 10, 48)[..., :35], robot[..., :35])
        torch.testing.assert_close(inputs["encoder"].reshape(2, 10, 48)[..., 35:], object_motion)

    def test_object_reference_history_joins_robot_history_by_step(self):
        policy = ActorCriticFuture(
            num_observations=2024,
            num_critic_observations=1734,
            num_motion_observations=35,
            num_motion_steps=1,
            num_priop_observations=92,
            num_history_steps=10,
            num_actions=29,
            num_object_observations=7,
            future_object_obs_per_step=13,
            history_object_obs_per_step=13,
        ).eval()
        inputs = {}

        def capture_history(_module, args):
            inputs["history"] = args[0]

        def capture_future(_module, args):
            inputs["future_object"] = args[1]

        history_projection = policy.actor.history_encoder.encoder[0]
        history_projection.register_forward_pre_hook(capture_history)
        policy.actor.future_encoder.register_forward_pre_hook(capture_future)
        observations = torch.arange(2 * 2024, dtype=torch.float32).reshape(2, 2024)

        with torch.inference_mode():
            actions = policy.act_inference(observations)

        self.assertEqual(actions.shape, (2, 29))
        self.assertEqual(history_projection.in_features, 140)
        history = inputs["history"].reshape(2, 10, 140)
        torch.testing.assert_close(history[..., :127], observations[:, 127:1397].reshape(2, 10, 127))
        torch.testing.assert_close(history[..., 127:], observations[:, 1894:2024].reshape(2, 10, 13))
        torch.testing.assert_close(inputs["future_object"], observations[:, 1764:1894].reshape(2, 10, 13))
