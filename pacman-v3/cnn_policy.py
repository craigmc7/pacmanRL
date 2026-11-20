"""CNN features extractor for the grid observation (obs_mode='grid', shape (10, 31, 28)).

WHY a custom extractor: SB3's default NatureCNN wants images of at least 36x36 (its first conv
has an 8x8 kernel, stride 4) and our maze is only 31x28. We use small 3x3 kernels instead.
SB3 also treats a float Box as "not an image", so it does not rescale or transpose it; we
still pass normalize_images=False in policy_kwargs so that stays true on every code path (the
planes are already floats in [0, 1]).

Shape walk (C,H,W): 10x31x28 -> conv s1 32x31x28 -> conv s2 64x16x14 -> conv s2 64x8x7
-> flatten 3584 -> linear 256.
"""
import torch
from torch import nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class GridCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, 3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        # Measure the flattened size with a dummy pass instead of hard-coding 3584.
        with torch.no_grad():
            n_flat = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, obs):
        return self.linear(self.cnn(obs))
