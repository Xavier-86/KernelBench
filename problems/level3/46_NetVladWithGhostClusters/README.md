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

## Formula and calculation

Omit the batch index and work on one sample at a time. Compute assignment probabilities over all six clusters, including the two ghost clusters. Keep only clusters 0 through 3 when accumulating residuals.

```text
s = descriptors @ assignment_weight^T + assignment_bias
m[j] = max_k s[j,k]
a[j,k] = exp(s[j,k] - m[j]) / sum_l exp(s[j,l] - m[j])
R[k,:] = sum_j a[j,k] * (descriptors[j,:] - centers[k,:])
```

Normalize each residual across its eight features. Flatten the four vectors in cluster order and normalize again.

```text
U[k,:] = R[k,:] / sqrt(sum_f R[k,f]^2)
v = flatten(U)
output = v / sqrt(sum_i v[i]^2)
```

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
