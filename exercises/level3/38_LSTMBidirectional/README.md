# 3/38 LSTMBidirectional

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | sequence | float32 | [8, 2, 8] |
| `inputs[1]` | initial_hidden | float32 | [2, 2, 8] |
| `inputs[2]` | initial_cell | float32 | [2, 2, 8] |
| `inputs[3]` | weight_ih | float32 | [2, 32, 8] |
| `inputs[4]` | weight_hh | float32 | [2, 32, 8] |
| `inputs[5]` | bias_ih | float32 | [2, 32] |
| `inputs[6]` | bias_hh | float32 | [2, 32] |
| `inputs[7]` | readout_weight | float32 | [4, 16] |
| `inputs[8]` | readout_bias | float32 | [4] |
| `output` | output | float32 | [2, 4] |

## Forward pass

1. Update the cell and hidden state with gates ordered input, forget, candidate, output.
2. Select the last sequence position.
3. Apply the readout weight and bias.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/38_LSTMBidirectional.py)
