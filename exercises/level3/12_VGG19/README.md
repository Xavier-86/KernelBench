# 3/12 VGG19

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 3, 3] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv2_weight | float32 | [8, 8, 3, 3] |
| `inputs[4]` | conv2_bias | float32 | [8] |
| `inputs[5]` | conv5_weight | float32 | [8, 8, 3, 3] |
| `inputs[6]` | conv5_bias | float32 | [8] |
| `inputs[7]` | conv7_weight | float32 | [8, 8, 3, 3] |
| `inputs[8]` | conv7_bias | float32 | [8] |
| `inputs[9]` | conv10_weight | float32 | [8, 8, 3, 3] |
| `inputs[10]` | conv10_bias | float32 | [8] |
| `inputs[11]` | conv12_weight | float32 | [8, 8, 3, 3] |
| `inputs[12]` | conv12_bias | float32 | [8] |
| `inputs[13]` | conv14_weight | float32 | [8, 8, 3, 3] |
| `inputs[14]` | conv14_bias | float32 | [8] |
| `inputs[15]` | conv16_weight | float32 | [8, 8, 3, 3] |
| `inputs[16]` | conv16_bias | float32 | [8] |
| `inputs[17]` | conv19_weight | float32 | [8, 8, 3, 3] |
| `inputs[18]` | conv19_bias | float32 | [8] |
| `inputs[19]` | conv21_weight | float32 | [8, 8, 3, 3] |
| `inputs[20]` | conv21_bias | float32 | [8] |
| `inputs[21]` | conv23_weight | float32 | [8, 8, 3, 3] |
| `inputs[22]` | conv23_bias | float32 | [8] |
| `inputs[23]` | conv25_weight | float32 | [8, 8, 3, 3] |
| `inputs[24]` | conv25_bias | float32 | [8] |
| `inputs[25]` | conv28_weight | float32 | [8, 8, 3, 3] |
| `inputs[26]` | conv28_bias | float32 | [8] |
| `inputs[27]` | conv30_weight | float32 | [8, 8, 3, 3] |
| `inputs[28]` | conv30_bias | float32 | [8] |
| `inputs[29]` | conv32_weight | float32 | [8, 8, 3, 3] |
| `inputs[30]` | conv32_bias | float32 | [8] |
| `inputs[31]` | conv34_weight | float32 | [8, 8, 3, 3] |
| `inputs[32]` | conv34_bias | float32 | [8] |
| `inputs[33]` | hidden_weight | float32 | [16, 8] |
| `inputs[34]` | hidden_bias | float32 | [16] |
| `inputs[35]` | classifier_weight | float32 | [10, 16] |
| `inputs[36]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Apply `conv2` with a 3x3 kernel, stride 1, padding 1 and groups 1.
4. Apply ReLU.
5. Compute `pooled`.
6. Apply `conv5` with a 3x3 kernel, stride 1, padding 1 and groups 1.
7. Apply ReLU.
8. Apply `conv7` with a 3x3 kernel, stride 1, padding 1 and groups 1.
9. Apply ReLU.
10. Compute `pooled`.
11. Apply `conv10` with a 3x3 kernel, stride 1, padding 1 and groups 1.
12. Apply ReLU.
13. Apply `conv12` with a 3x3 kernel, stride 1, padding 1 and groups 1.
14. Apply ReLU.
15. Apply `conv14` with a 3x3 kernel, stride 1, padding 1 and groups 1.
16. Apply ReLU.
17. Apply `conv16` with a 3x3 kernel, stride 1, padding 1 and groups 1.
18. Apply ReLU.
19. Compute `pooled`.
20. Apply `conv19` with a 3x3 kernel, stride 1, padding 1 and groups 1.
21. Apply ReLU.
22. Apply `conv21` with a 3x3 kernel, stride 1, padding 1 and groups 1.
23. Apply ReLU.
24. Apply `conv23` with a 3x3 kernel, stride 1, padding 1 and groups 1.
25. Apply ReLU.
26. Apply `conv25` with a 3x3 kernel, stride 1, padding 1 and groups 1.
27. Apply ReLU.
28. Compute `pooled`.
29. Apply `conv28` with a 3x3 kernel, stride 1, padding 1 and groups 1.
30. Apply ReLU.
31. Apply `conv30` with a 3x3 kernel, stride 1, padding 1 and groups 1.
32. Apply ReLU.
33. Apply `conv32` with a 3x3 kernel, stride 1, padding 1 and groups 1.
34. Apply ReLU.
35. Apply `conv34` with a 3x3 kernel, stride 1, padding 1 and groups 1.
36. Apply ReLU.
37. Compute `hidden`.
38. Apply ReLU.
39. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/12_VGG19.py)
