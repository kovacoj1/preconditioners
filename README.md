# RL-Preconditioner

Reinforcement Learning for Learning Adaptive Preconditioners for Iterative Linear Solvers (CG/PCG).

This project uses deep RL (e.g., PPO) to learn policies that generate or tune preconditioners for sparse linear systems, treating the conjugate gradient solver as the RL environment. The goal is faster convergence on families of similar matrices (e.g., from discretized PDEs) by rewarding rapid residual/error reduction.

## Motivation
Traditional preconditioners (ILU, AMG, etc.) require manual tuning. RL can discover effective, problem-specific strategies automatically by directly optimizing convergence speed.


GAT/GNN with Attention: Scalable to large sparse graphs (O(E) complexity, E=nonzeros), local focus → fast and stable. Great starting point.
	- `gnn` + `attention layer`

- computational costs (inference) should be independend of matrix size
