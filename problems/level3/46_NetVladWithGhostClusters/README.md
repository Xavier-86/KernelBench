# 3/46 NetVladWithGhostClusters

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `descriptors` | float32 | `[2, 12, 8]` |
| `inputs[1]` | `centers` | float32 | `[4, 8]` |
| `inputs[2]` | `assignment_weight` | float32 | `[6, 8]` |
| `inputs[3]` | `assignment_bias` | float32 | `[6]` |
| `output` | `output` | float32 | `[2, 32]` |

## Forward pass

For each linear layer, compute `x @ weightᵀ + bias` using the matching parameters.

1. Apply the `assignment` linear layer to each descriptor and take softmax over all clusters.
2. Weight each descriptor minus its cluster center by its softmax assignment. Sum over descriptors and keep the first four clusters.
3. Normalize the residual vector within each cluster.
4. Flatten the clusters and apply L2 normalization.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
