# 3/24 EfficientNetB2

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 3, 3] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv2_weight | float32 | [16, 8, 1, 1] |
| `inputs[4]` | conv2_bias | float32 | [16] |
| `inputs[5]` | conv4_weight | float32 | [16, 1, 3, 3] |
| `inputs[6]` | conv4_bias | float32 | [16] |
| `inputs[7]` | shrink7_weight | float32 | [4, 16] |
| `inputs[8]` | shrink7_bias | float32 | [4] |
| `inputs[9]` | expand9_weight | float32 | [16, 4] |
| `inputs[10]` | expand9_bias | float32 | [16] |
| `inputs[11]` | conv11_weight | float32 | [8, 16, 1, 1] |
| `inputs[12]` | conv11_bias | float32 | [8] |
| `inputs[13]` | conv14_weight | float32 | [16, 8, 1, 1] |
| `inputs[14]` | conv14_bias | float32 | [16] |
| `inputs[15]` | conv16_weight | float32 | [16, 1, 3, 3] |
| `inputs[16]` | conv16_bias | float32 | [16] |
| `inputs[17]` | shrink19_weight | float32 | [4, 16] |
| `inputs[18]` | shrink19_bias | float32 | [4] |
| `inputs[19]` | expand21_weight | float32 | [16, 4] |
| `inputs[20]` | expand21_bias | float32 | [16] |
| `inputs[21]` | conv23_weight | float32 | [8, 16, 1, 1] |
| `inputs[22]` | conv23_bias | float32 | [8] |
| `inputs[23]` | conv25_weight | float32 | [16, 8, 1, 1] |
| `inputs[24]` | conv25_bias | float32 | [16] |
| `inputs[25]` | conv27_weight | float32 | [16, 1, 3, 3] |
| `inputs[26]` | conv27_bias | float32 | [16] |
| `inputs[27]` | shrink30_weight | float32 | [4, 16] |
| `inputs[28]` | shrink30_bias | float32 | [4] |
| `inputs[29]` | expand32_weight | float32 | [16, 4] |
| `inputs[30]` | expand32_bias | float32 | [16] |
| `inputs[31]` | conv34_weight | float32 | [8, 16, 1, 1] |
| `inputs[32]` | conv34_bias | float32 | [8] |
| `inputs[33]` | conv36_weight | float32 | [16, 8, 1, 1] |
| `inputs[34]` | conv36_bias | float32 | [16] |
| `inputs[35]` | conv38_weight | float32 | [16, 1, 3, 3] |
| `inputs[36]` | conv38_bias | float32 | [16] |
| `inputs[37]` | shrink41_weight | float32 | [4, 16] |
| `inputs[38]` | shrink41_bias | float32 | [4] |
| `inputs[39]` | expand43_weight | float32 | [16, 4] |
| `inputs[40]` | expand43_bias | float32 | [16] |
| `inputs[41]` | conv45_weight | float32 | [8, 16, 1, 1] |
| `inputs[42]` | conv45_bias | float32 | [8] |
| `inputs[43]` | classifier_weight | float32 | [10, 8] |
| `inputs[44]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Apply `conv2` with a 1x1 kernel, stride 1, padding 1 and groups 1.
4. Apply SiLU.
5. Apply `conv4` with a 3x3 kernel, stride 1, padding 1 and groups 16.
6. Apply SiLU.
7. Compute `pooled`.
8. Compute `shrink7`.
9. Apply SiLU.
10. Compute `expand9`.
11. Scale each channel by its sigmoid gate.
12. Apply `conv11` with a 1x1 kernel, stride 1, padding 1 and groups 1.
13. Add the residual connection.
14. Compute `pooled`.
15. Apply `conv14` with a 1x1 kernel, stride 1, padding 1 and groups 1.
16. Apply SiLU.
17. Apply `conv16` with a 3x3 kernel, stride 1, padding 1 and groups 16.
18. Apply SiLU.
19. Compute `pooled`.
20. Compute `shrink19`.
21. Apply SiLU.
22. Compute `expand21`.
23. Scale each channel by its sigmoid gate.
24. Apply `conv23` with a 1x1 kernel, stride 1, padding 1 and groups 1.
25. Add the residual connection.
26. Apply `conv25` with a 1x1 kernel, stride 1, padding 1 and groups 1.
27. Apply SiLU.
28. Apply `conv27` with a 3x3 kernel, stride 1, padding 1 and groups 16.
29. Apply SiLU.
30. Compute `pooled`.
31. Compute `shrink30`.
32. Apply SiLU.
33. Compute `expand32`.
34. Scale each channel by its sigmoid gate.
35. Apply `conv34` with a 1x1 kernel, stride 1, padding 1 and groups 1.
36. Add the residual connection.
37. Apply `conv36` with a 1x1 kernel, stride 1, padding 1 and groups 1.
38. Apply SiLU.
39. Apply `conv38` with a 3x3 kernel, stride 1, padding 1 and groups 16.
40. Apply SiLU.
41. Compute `pooled`.
42. Compute `shrink41`.
43. Apply SiLU.
44. Compute `expand43`.
45. Scale each channel by its sigmoid gate.
46. Apply `conv45` with a 1x1 kernel, stride 1, padding 1 and groups 1.
47. Add the residual connection.
48. Compute `pooled`.
49. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/24_EfficientNetB2.py)
