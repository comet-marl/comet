import torch
import torch.nn as nn


class Actor(nn.Module):
    def __init__(self, in_dim, act_dim=4, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, h):
        raw = self.net(h)
        cont = torch.tanh(raw[..., :3])       # 速度、航向、航迹角
        fire = torch.sigmoid(raw[..., 3:4])   # 开火概率
        return torch.cat([cont, fire], dim=-1)