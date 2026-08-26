"""
beta_distribution.py
====================
Beta(alpha>=1, beta>=1) policy distribution for Stable-Baselines3 v2.3.x PPO.

Chou et al. 2017 (ICML) parameterization:
    alpha = softplus(alpha_raw) + 1
    beta  = softplus(beta_raw)  + 1
restricts alpha, beta to [1, +inf) — distributions are unimodal interior,
no boundary mass possible. This is the "no-clipping" stress test for H3.

Tested with: stable_baselines3==2.3.0, gymnasium==0.29, torch==2.8.0
"""
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Independent

from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.policies import ActorCriticPolicy


class BetaDistribution(Distribution):
    """Independent Beta per action dim, Chou et al. 2017 parameterization."""

    def __init__(self, action_dim: int):
        super().__init__()
        self.action_dim = action_dim
        self.distribution = None
        self._alpha = None
        self._beta = None

    def proba_distribution_net(self, latent_dim: int, log_std_init: float = 0.0):
        """Returns (action_net, dummy_log_std). action_net outputs 2*D values."""
        action_net = nn.Linear(latent_dim, 2 * self.action_dim)
        log_std = nn.Parameter(th.zeros(self.action_dim), requires_grad=False)
        return action_net, log_std

    def proba_distribution(self, action_params: th.Tensor, log_std: th.Tensor = None):
        alpha_raw, beta_raw = action_params.chunk(2, dim=-1)
        alpha = (F.softplus(alpha_raw) + 1.0).clamp(max=1e3)
        beta = (F.softplus(beta_raw) + 1.0).clamp(max=1e3)
        self._alpha = alpha
        self._beta = beta
        self.distribution = Independent(Beta(alpha, beta), 1)
        return self

    def log_prob(self, actions: th.Tensor) -> th.Tensor:
        a = actions.clamp(min=1e-6, max=1.0 - 1e-6)
        return self.distribution.log_prob(a)

    def entropy(self) -> th.Tensor:
        return self.distribution.entropy()

    def sample(self) -> th.Tensor:
        return self.distribution.rsample()

    def mode(self) -> th.Tensor:
        a, b = self._alpha, self._beta
        denom = (a + b - 2.0).clamp(min=1e-3)
        return ((a - 1.0) / denom).clamp(0.0, 1.0)

    def actions_from_params(self, action_params, deterministic=False, log_std=None):
        self.proba_distribution(action_params)
        return self.mode() if deterministic else self.sample()

    def log_prob_from_params(self, action_params, log_std=None):
        actions = self.actions_from_params(action_params)
        return actions, self.log_prob(actions)


class BetaPolicy(ActorCriticPolicy):
    """SB3 ActorCriticPolicy using BetaDistribution. Action space must be Box [0,1]^d."""

    def _build(self, lr_schedule):
        # Build mlp_extractor via SB3's own helper
        self._build_mlp_extractor()

        action_dim = int(np.prod(self.action_space.shape))
        self.action_dist = BetaDistribution(action_dim)

        latent_dim_pi = self.mlp_extractor.latent_dim_pi
        self.action_net, self.log_std = self.action_dist.proba_distribution_net(
            latent_dim=latent_dim_pi, log_std_init=0.0
        )
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)

        # Orthogonal init: action_net gain=0.01 -> alpha_raw,beta_raw near 0
        # -> alpha,beta near softplus(0)+1 = 1.69 (near-uniform Beta start)
        if self.ortho_init:
            module_gains = {
                self.features_extractor: np.sqrt(2),
                self.mlp_extractor: np.sqrt(2),
                self.action_net: 0.01,
                self.value_net: 1.0,
            }
            if not self.share_features_extractor:
                module_gains[self.pi_features_extractor] = np.sqrt(2)
                module_gains[self.vf_features_extractor] = np.sqrt(2)
                del module_gains[self.features_extractor]
            for module, gain in module_gains.items():
                module.apply(lambda m: self.init_weights(m, gain))

        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> BetaDistribution:
        return self.action_dist.proba_distribution(self.action_net(latent_pi))

    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        features = self.extract_features(observation)
        if self.share_features_extractor:
            latent_pi, _ = self.mlp_extractor(features)
        else:
            pi_features, _ = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
        dist = self._get_action_dist_from_latent(latent_pi)
        return dist.get_actions(deterministic=deterministic)
