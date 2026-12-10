import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch

from models.gat_encoder import GATEncoder
from models.actor import Actor
from models.critic import Critic


class OUNoise:
    def __init__(self, size, theta, sigma):
        self.size = size
        self.theta = theta
        self.sigma = sigma
        self.state = np.zeros(size)

    def reset(self):
        self.state = np.zeros(self.size)

    def sample(self):
        dx = self.theta * (-self.state) + self.sigma * np.random.randn(self.size)
        self.state = self.state + dx
        return self.state.copy()


class MADDPG:
    def __init__(self, cfg, n_agents, obs_dim_per_agent, act_dim=4):
        self.cfg = cfg
        self.n_agents = n_agents
        self.act_dim = act_dim
        self.obs_dim = obs_dim_per_agent

        gat_cfg = cfg["gat"]
        m_cfg = cfg["maddpg"]
        self.gamma = m_cfg["gamma"]
        self.tau = m_cfg["tau"]

        self.gat = GATEncoder(
            gat_cfg["in_dim"], gat_cfg["hidden_dim"], gat_cfg["out_dim"],
            gat_cfg["heads"], gat_cfg["num_layers"], gat_cfg["dropout"],
        )
        self.actors = [Actor(self.obs_dim, act_dim) for _ in range(n_agents)]
        self.critics = [Critic(self.obs_dim * n_agents, act_dim * n_agents)
                        for _ in range(n_agents)]
        self.actor_targets = [Actor(self.obs_dim, act_dim) for _ in range(n_agents)]
        self.critic_targets = [Critic(self.obs_dim * n_agents, act_dim * n_agents)
                               for _ in range(n_agents)]

        for i in range(n_agents):
            self.actor_targets[i].load_state_dict(self.actors[i].state_dict())
            self.critic_targets[i].load_state_dict(self.critics[i].state_dict())

        self.gat_optimizer = torch.optim.Adam(self.gat.parameters(), lr=m_cfg["lr_critic"])
        self.actor_optimizers = [torch.optim.Adam(a.parameters(), lr=m_cfg["lr_actor"])
                                 for a in self.actors]
        self.critic_optimizers = [torch.optim.Adam(c.parameters(), lr=m_cfg["lr_critic"])
                                  for c in self.critics]

        self.noises = [OUNoise(act_dim, m_cfg["ou_theta"], m_cfg["ou_sigma"])
                       for _ in range(n_agents)]
        self.noise_scale = 1.0

    def reset_noise(self):
        for n in self.noises:
            n.reset()

    # ---------- 编码 ----------
    def _build_batch(self, graph_list):
        data_list = []
        for g in graph_list:
            data_list.append(Data(
                x=torch.tensor(g["x"], dtype=torch.float32),
                edge_index=torch.tensor(g["edge_index"], dtype=torch.long),
            ))
        return Batch.from_data_list(data_list)

    def encode_obs(self, obs_list_batch):
        """obs_list_batch: 长度 B 的列表，每项是长度 K 的 obs dict 列表。"""
        B = len(obs_list_batch)
        K = self.n_agents
        embeds = []
        for k in range(K):
            graphs = [obs_list_batch[b][k] for b in range(B)]
            batch = self._build_batch(graphs)
            out = self.gat(batch.x, batch.edge_index)          # (N_total, out_dim)
            ego = out[batch.ptr[:-1]]                          # (B, out_dim)
            asset_rel = torch.tensor(
                np.stack([g["asset_rel"] for g in graphs]), dtype=torch.float32
            )                                                  # (B, 3)
            embeds.append(torch.cat([ego, asset_rel], dim=-1))
        return torch.cat(embeds, dim=-1)                       # (B, K*obs_dim)

    # ---------- 决策 ----------
    def act(self, obs_list, add_noise=True):
        with torch.no_grad():
            H = self.encode_obs([obs_list])
        H_r = H.view(1, self.n_agents, self.obs_dim)
        actions = []
        for i in range(self.n_agents):
            a = self.actors[i](H_r[:, i, :]).cpu().numpy()[0]
            if add_noise:
                a = a + self.noises[i].sample() * self.noise_scale
                a[:3] = np.clip(a[:3], -1.0, 1.0)
                a[3] = np.clip(a[3], 0.0, 1.0)
            actions.append(a)
        return actions

    # ---------- 训练 ----------
    def update(self, buffer, batch_size):
        if len(buffer) < batch_size:
            return {}

        transitions = buffer.sample(batch_size)
        B, K = batch_size, self.n_agents

        obs_list = [t[0] for t in transitions]
        next_obs_list = [t[3] for t in transitions]
        U = torch.tensor(
            np.stack([np.stack(t[1]) for t in transitions]).reshape(B, -1),
            dtype=torch.float32,
        )
        R = torch.tensor([t[2] for t in transitions], dtype=torch.float32).unsqueeze(-1)
        D = torch.tensor([1.0 if t[4] else 0.0 for t in transitions],
                         dtype=torch.float32).unsqueeze(-1)

        # ---- Critic 更新（同时更新 GAT）----
        H = self.encode_obs(obs_list)
        with torch.no_grad():
            H_next = self.encode_obs(next_obs_list)
            H_next_r = H_next.view(B, K, self.obs_dim)
            U_next = torch.cat(
                [self.actor_targets[i](H_next_r[:, i, :]) for i in range(K)], dim=-1
            )

        self.gat_optimizer.zero_grad()
        for opt in self.critic_optimizers:
            opt.zero_grad()

        critic_loss = 0.0
        for i in range(K):
            with torch.no_grad():
                y = R + self.gamma * (1.0 - D) * self.critic_targets[i](H_next, U_next)
            q = self.critics[i](H, U)
            critic_loss = critic_loss + F.mse_loss(q, y)

        critic_loss.backward()
        self.gat_optimizer.step()
        for opt in self.critic_optimizers:
            opt.step()

        # ---- Actor 更新（H detach，避免梯度回传 GAT 与 Critic）----
        with torch.no_grad():
            H_det = self.encode_obs(obs_list)
        H_det_r = H_det.view(B, K, self.obs_dim)

        actor_loss = 0.0
        for i in range(K):
            acts = []
            for j in range(K):
                a_j = self.actors[j](H_det_r[:, j, :])
                if j != i:
                    a_j = a_j.detach()
                acts.append(a_j)
            U_i = torch.cat(acts, dim=-1)
            actor_loss = actor_loss - self.critics[i](H_det, U_i).mean()

        for opt in self.actor_optimizers:
            opt.zero_grad()
        actor_loss.backward()
        for opt in self.actor_optimizers:
            opt.step()

        self._soft_update()

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
        }

    def _soft_update(self):
        tau = self.tau
        for i in range(self.n_agents):
            for tp, p in zip(self.actor_targets[i].parameters(), self.actors[i].parameters()):
                tp.data.copy_(tau * p.data + (1 - tau) * tp.data)
            for tp, p in zip(self.critic_targets[i].parameters(), self.critics[i].parameters()):
                tp.data.copy_(tau * p.data + (1 - tau) * tp.data)

    # ---------- 保存/加载 ----------
    def save(self, path):
        torch.save({
            "gat": self.gat.state_dict(),
            "actors": [a.state_dict() for a in self.actors],
            "critics": [c.state_dict() for c in self.critics],
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location="cpu")
        self.gat.load_state_dict(ckpt["gat"])
        for i in range(self.n_agents):
            self.actors[i].load_state_dict(ckpt["actors"][i])
            self.critics[i].load_state_dict(ckpt["critics"][i])