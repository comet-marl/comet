import os
import sys
import yaml
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "configs", "default.yaml")
DEFAULT_CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "comet_final.pt")

from envs.comet_env import CometEnv
from algorithms.maddpg import MADDPG


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    cfg = load_cfg(DEFAULT_CONFIG)
    ckpt = DEFAULT_CKPT
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")

    K = cfg["env"]["n_blue"]
    obs_dim = cfg["gat"]["out_dim"] + 3
    agent = MADDPG(cfg, K, obs_dim, act_dim=4)
    agent.load(ckpt)

    env = CometEnv(cfg, seed=1234)
    n_eval = 50
    asset_survive = 0
    total_kills_high = 0
    total_kills_low = 0

    for ep in range(n_eval):
        obs = env.reset(seed=10000 + ep)
        agent.reset_noise()
        done = False
        info = {}
        while not done:
            actions = agent.act(obs, add_noise=False)
            obs, _, done, info = env.step(actions)

        asset_survive += int(info.get("asset_alive", False))
        total_kills_high += info.get("kills_high", 0)
        total_kills_low += info.get("kills_low", 0)

    print(f"eval episodes: {n_eval}")
    print(f"asset survival rate: {asset_survive / n_eval:.3f}")
    print(f"avg high-value kills: {total_kills_high / n_eval:.2f}")
    print(f"avg low-value kills:  {total_kills_low / n_eval:.2f}")


if __name__ == "__main__":
    main()