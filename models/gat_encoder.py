import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GATEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, heads, num_layers, dropout=0.1):
        super().__init__()
        assert num_layers >= 1
        self.dropout = dropout
        self.convs = nn.ModuleList()

        if num_layers == 1:
            self.convs.append(GATConv(in_dim, out_dim, heads=heads,
                                      concat=False, dropout=dropout))
        else:
            self.convs.append(GATConv(in_dim, hidden_dim, heads=heads,
                                      concat=True, dropout=dropout))
            for _ in range(num_layers - 2):
                self.convs.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads,
                                          concat=True, dropout=dropout))
            self.convs.append(GATConv(hidden_dim * heads, out_dim, heads=heads,
                                      concat=False, dropout=dropout))

    def forward(self, x, edge_index):
        """返回所有节点的 embedding，形状 (N, out_dim)。"""
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x