# COMET: Countering Aerial Motorboat Swarms with Topology-Embedded MARL

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-red.svg)](https://pytorch.org/)

This repository contains the official PyTorch implementation of the paper **"Countering Aerial Motorboat Swarms with COMET: A Topology-Embedded Multi-Agent Reinforcement Learning Model"**. 

COMET (Countering Multi-agent with Embedded Topology) is a novel counter-swarm framework that shifts from isolated target interception to intelligent network disruption. It models the dynamic battlefield as a heterogeneous graph and uses a Graph Attention Network (GAT) to extract topological intelligence, which is then fed into an enhanced Multi-Agent Deep Deterministic Policy Gradient (MADDPG) framework.

## 🌟 Key Features

- **Dynamic Heterogeneous Graph**: Models both red and blue agents as nodes with kinematic and communication edges.
- **GAT Topology Encoder**: Extracts high-level features to identify critical nodes (e.g., leaders, relays) within the enemy's cooperative structure.
- **Enhanced MADDPG (CTDE)**: Centralized training with decentralized execution. Decentralized actors rely only on local subgraphs, while centralized critics use the global topological state.
- **Network-Centric Reward**: A composite reward function that prioritizes cost-exchange ratios and explicitly rewards the disruption of the enemy's communication topology (Topology Disruption \(\delta\)).
- **Real-time 3D Visualization**: Includes a Matplotlib-based interactive demo to observe swarm dynamics and interceptions.

## 🛠️ Installation & Requirements

We recommend using **Conda** to manage the environment to avoid dependency conflicts.

```bash
# 1. Create and activate a conda environment
conda create -n comet python=3.11 -y
conda activate comet

# 2. Install PyTorch (Please adjust the CUDA version according to your GPU)
# For CUDA 12.4:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
# For CPU only:
# pip install torch torchvision torchaudio

# 3. Install PyTorch Geometric (PyG)
pip install torch_geometric

# 4. Install other dependencies
pip install -r requirements.txt
