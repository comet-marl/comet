import sys
import torch
import torch_geometric
import gymnasium
import pettingzoo
import numpy as np

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA version:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
print("PyG:", torch_geometric.__version__)
print("Gymnasium:", gymnasium.__version__)
print("PettingZoo:", pettingzoo.__version__)

# 最小 GAT 前向测试
from torch_geometric.nn import GATConv
x = torch.randn(5, 8)
edge_index = torch.tensor([[0,1,2,3,4],[1,2,3,4,0]], dtype=torch.long)
gat = GATConv(8, 4, heads=2)
out = gat(x, edge_index)
print("GAT output shape:", out.shape)  # 期望 [5, 8]（2 heads × 4）