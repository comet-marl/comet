import os
import sys
import yaml
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "configs", "default.yaml")

from envs.comet_env import CometEnv
from algorithms.maddpg import MADDPG
from algorithms.replay_buffer import ReplayBuffer


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    cfg = load_cfg(DEFAULT_CONFIG)
    seed = cfg["train"]["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = CometEnv(cfg, seed=seed)
    K = cfg["env"]["n_blue"]
    obs_dim = cfg["gat"]["out_dim"] + 3
    agent = MADDPG(cfg, K, obs_dim, act_dim=4)
    buffer = ReplayBuffer(cfg["maddpg"]["buffer_size"], K)

    total_steps = 0
    # checkpoint_dir 若是相对路径，转成相对项目根目录，避免落到 scripts/ 下
    ckpt_dir = cfg["train"]["checkpoint_dir"]
    if not os.path.isabs(ckpt_dir):
        ckpt_dir = os.path.join(PROJECT_ROOT, ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)

    for ep in range(cfg["train"]["episodes"]):
        obs = env.reset(seed=seed + ep)
        agent.reset_noise()
        ep_reward = 0.0
        done = False
        info = {}

        while not done:
            if total_steps < cfg["train"]["warmup_steps"]:
                actions = []
                for _ in range(K):
                    a = np.random.uniform(-1, 1, 4)
                    a[3] = np.random.uniform(0, 1)
                    actions.append(a)
            else:
                actions = agent.act(obs, add_noise=True)

            next_obs, reward, done, info = env.step(actions)
            buffer.push(obs, actions, reward, next_obs, done)

            obs = next_obs
            ep_reward += reward
            total_steps += 1

            if total_steps >= cfg["train"]["warmup_steps"]:
                agent.update(buffer, cfg["maddpg"]["batch_size"])
                agent.noise_scale = max(
                    cfg["maddpg"]["noise_min"],
                    agent.noise_scale * cfg["maddpg"]["noise_decay"],
                )

        if ep % cfg["train"]["log_interval"] == 0:
            print(
                f"[ep {ep:4d}] reward={ep_reward:8.2f} steps={env.step_count:3d} "
                f"asset_alive={info.get('asset_alive')} red_alive={info.get('red_alive')} "
                f"noise={agent.noise_scale:.3f}"
            )
        if ep % cfg["train"]["save_interval"] == 0:
            agent.save(os.path.join(ckpt_dir, f"comet_ep{ep}.pt"))

    agent.save(os.path.join(ckpt_dir, "comet_final.pt"))


if __name__ == "__main__":
    main()