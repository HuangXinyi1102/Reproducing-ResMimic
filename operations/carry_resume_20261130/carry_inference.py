"""Inference adapter for the office carry checkpoint's recorded observation layout.

Keep torch imports lazy: the viewer must import Isaac Gym before PyTorch.
"""

from pathlib import Path
from types import SimpleNamespace


def observation_layout(env_cfg, policy_cfg):
    env = env_cfg.env
    current = int(env.n_mimic_obs) + int(env.n_proprio)
    if int(policy_cfg.get("n_obs_single", current)) != current:
        raise RuntimeError("Saved policy and environment disagree on the current observation size.")
    object_size = int(policy_cfg.get("num_object_observations", 7 if env.nonblind else 0))
    if object_size != (7 if env.nonblind else 0):
        raise RuntimeError("Saved policy object observation size disagrees with the scene.")
    history_end = current * (int(env.history_len) + 1)
    future = int(policy_cfg["num_future_observations"])
    if future != int(env.n_future_obs) or int(getattr(env, "n_masked_priv_info", 0)) != 0:
        raise RuntimeError("Unsupported saved future/masked observation layout.")
    full_size = history_end + object_size + future
    if full_size != int(env.num_observations):
        raise RuntimeError("Saved observation width {} does not match {}.".format(
            env.num_observations, full_size))
    return {"full_size": full_size, "history_end": history_end, "object_size": object_size,
            "future_start": history_end + object_size, "policy_size": history_end + future}


def policy_observations(observations, layout):
    """Normalize the complete observation first, then call this to remove object pose."""
    import torch
    if observations.shape[-1] != layout["full_size"]:
        raise RuntimeError("Unexpected carry observation tensor width: {}".format(observations.shape[-1]))
    return torch.cat((observations[:, :layout["history_end"]],
                      observations[:, layout["future_start"]:layout["full_size"]]), dim=-1)


def build_residual_network(env_cfg, policy_cfg):
    from rsl_rl.modules.actor_critic_future import ActorCriticFuture
    layout = observation_layout(env_cfg, policy_cfg)
    parameters = dict(policy_cfg)
    # The trained 511-wide backbone does not concatenate the object pose. The
    # adapter removes those seven values after full-width observation normalization.
    for name in ["base_policy_path", "nonblind", "n_obs_single", "num_object_observations"]:
        parameters.pop(name, None)
    model = ActorCriticFuture(
        num_observations=layout["policy_size"],
        num_critic_observations=int(env_cfg.env.num_privileged_obs),
        num_motion_observations=int(env_cfg.env.n_mimic_obs),
        num_motion_steps=len(env_cfg.env.tar_motion_steps),
        num_priop_observations=int(env_cfg.env.n_proprio),
        num_history_steps=int(env_cfg.env.history_len),
        num_actions=int(env_cfg.env.num_actions),
        **parameters)
    return model, layout


def load_inference(env_cfg, policy_cfg, checkpoint, device):
    import torch
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model, layout = build_residual_network(env_cfg, policy_cfg)
    model = model.to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    normalizer = state["normalizer"] if env_cfg.env.normalize_obs else None
    if normalizer is not None and tuple(normalizer.get_shape()) != (layout["full_size"],):
        raise RuntimeError("Checkpoint normalizer size does not match the saved full observation.")
    base_path = Path(policy_cfg["base_policy_path"])
    if not base_path.is_file():
        raise RuntimeError("Missing local GMT base policy: {}".format(base_path))
    base = torch.jit.load(str(base_path), map_location=device)
    base.eval()
    # ScriptModule does not support Module.requires_grad_(). Its parameter
    # tensors do support requires_grad_, as in the original training loader.
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    next_iteration = int(state.get("next_iteration", state["iter"]))
    return SimpleNamespace(model=model, normalizer=normalizer, base=base,
                           layout=layout, next_iteration=next_iteration)


def inference_actions(inference, observations):
    normalized = (inference.normalizer.normalize(observations)
                  if inference.normalizer is not None else observations)
    residual = inference.model.act_inference(policy_observations(normalized, inference.layout))
    base = inference.base(policy_observations(observations, inference.layout))
    return base + residual
