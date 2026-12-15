# 3/46 NetVladWithGhostClusters

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | descriptors | float32 | [2, 12, 8] |
| `inputs[1]` | centers | float32 | [4, 8] |
| `inputs[2]` | assignment_weight | float32 | [6, 8] |
| `inputs[3]` | assignment_bias | float32 | [6] |
| `output` | output | float32 | [2, 32] |

## Forward pass

1. Compute `assignment`.
2. Weight each descriptor minus its cluster center by its softmax assignment. Sum over descriptors and discard ghost clusters.
3. Normalize the residual vector within each cluster.
4. Flatten the clusters and apply L2 normalization.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/46_NetVladWithGhostClusters.py)
