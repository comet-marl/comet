import torch
import torch.nn as nn


class Critic(nn.Module):
    def __init__(self, state_dim, joint_act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + joint_act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, H, U):
        return self.net(torch.cat([H, U], dim=-1))