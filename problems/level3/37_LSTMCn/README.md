# 3/37 LSTMCn

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | sequence | float32 | [8, 2, 8] |
| `inputs[1]` | initial_hidden | float32 | [1, 2, 8] |
| `inputs[2]` | initial_cell | float32 | [1, 2, 8] |
| `inputs[3]` | weight_ih | float32 | [1, 32, 8] |
| `inputs[4]` | weight_hh | float32 | [1, 32, 8] |
| `inputs[5]` | bias_ih | float32 | [1, 32] |
| `inputs[6]` | bias_hh | float32 | [1, 32] |
| `output` | output | float32 | [1, 2, 8] |

## Forward pass

1. Update the cell and hidden state with gates ordered input, forget, candidate, output.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/37_LSTMCn.py)
