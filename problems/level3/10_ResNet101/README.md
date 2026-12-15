# 3/10 ResNet101

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 3, 3] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv2_weight | float32 | [4, 8, 1, 1] |
| `inputs[4]` | conv2_bias | float32 | [4] |
| `inputs[5]` | conv4_weight | float32 | [4, 4, 3, 3] |
| `inputs[6]` | conv4_bias | float32 | [4] |
| `inputs[7]` | conv6_weight | float32 | [8, 4, 1, 1] |
| `inputs[8]` | conv6_bias | float32 | [8] |
| `inputs[9]` | conv9_weight | float32 | [4, 8, 1, 1] |
| `inputs[10]` | conv9_bias | float32 | [4] |
| `inputs[11]` | conv11_weight | float32 | [4, 4, 3, 3] |
| `inputs[12]` | conv11_bias | float32 | [4] |
| `inputs[13]` | conv13_weight | float32 | [8, 4, 1, 1] |
| `inputs[14]` | conv13_bias | float32 | [8] |
| `inputs[15]` | conv17_weight | float32 | [4, 8, 1, 1] |
| `inputs[16]` | conv17_bias | float32 | [4] |
| `inputs[17]` | conv19_weight | float32 | [4, 4, 3, 3] |
| `inputs[18]` | conv19_bias | float32 | [4] |
| `inputs[19]` | conv21_weight | float32 | [8, 4, 1, 1] |
| `inputs[20]` | conv21_bias | float32 | [8] |
| `inputs[21]` | conv24_weight | float32 | [4, 8, 1, 1] |
| `inputs[22]` | conv24_bias | float32 | [4] |
| `inputs[23]` | conv26_weight | float32 | [4, 4, 3, 3] |
| `inputs[24]` | conv26_bias | float32 | [4] |
| `inputs[25]` | conv28_weight | float32 | [8, 4, 1, 1] |
| `inputs[26]` | conv28_bias | float32 | [8] |
| `inputs[27]` | conv32_weight | float32 | [4, 8, 1, 1] |
| `inputs[28]` | conv32_bias | float32 | [4] |
| `inputs[29]` | conv34_weight | float32 | [4, 4, 3, 3] |
| `inputs[30]` | conv34_bias | float32 | [4] |
| `inputs[31]` | conv36_weight | float32 | [8, 4, 1, 1] |
| `inputs[32]` | conv36_bias | float32 | [8] |
| `inputs[33]` | conv39_weight | float32 | [4, 8, 1, 1] |
| `inputs[34]` | conv39_bias | float32 | [4] |
| `inputs[35]` | conv41_weight | float32 | [4, 4, 3, 3] |
| `inputs[36]` | conv41_bias | float32 | [4] |
| `inputs[37]` | conv43_weight | float32 | [8, 4, 1, 1] |
| `inputs[38]` | conv43_bias | float32 | [8] |
| `inputs[39]` | conv47_weight | float32 | [4, 8, 1, 1] |
| `inputs[40]` | conv47_bias | float32 | [4] |
| `inputs[41]` | conv49_weight | float32 | [4, 4, 3, 3] |
| `inputs[42]` | conv49_bias | float32 | [4] |
| `inputs[43]` | conv51_weight | float32 | [8, 4, 1, 1] |
| `inputs[44]` | conv51_bias | float32 | [8] |
| `inputs[45]` | conv54_weight | float32 | [4, 8, 1, 1] |
| `inputs[46]` | conv54_bias | float32 | [4] |
| `inputs[47]` | conv56_weight | float32 | [4, 4, 3, 3] |
| `inputs[48]` | conv56_bias | float32 | [4] |
| `inputs[49]` | conv58_weight | float32 | [8, 4, 1, 1] |
| `inputs[50]` | conv58_bias | float32 | [8] |
| `inputs[51]` | classifier_weight | float32 | [10, 8] |
| `inputs[52]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Apply `conv2` with a 1x1 kernel, stride 1, padding 1 and groups 1.
4. Apply ReLU.
5. Apply `conv4` with a 3x3 kernel, stride 1, padding 1 and groups 1.
6. Apply ReLU.
7. Apply `conv6` with a 1x1 kernel, stride 1, padding 1 and groups 1.
8. Add the residual connection.
9. Apply ReLU.
10. Apply `conv9` with a 1x1 kernel, stride 1, padding 1 and groups 1.
11. Apply ReLU.
12. Apply `conv11` with a 3x3 kernel, stride 1, padding 1 and groups 1.
13. Apply ReLU.
14. Apply `conv13` with a 1x1 kernel, stride 1, padding 1 and groups 1.
15. Add the residual connection.
16. Apply ReLU.
17. Compute `pooled`.
18. Apply `conv17` with a 1x1 kernel, stride 1, padding 1 and groups 1.
19. Apply ReLU.
20. Apply `conv19` with a 3x3 kernel, stride 1, padding 1 and groups 1.
21. Apply ReLU.
22. Apply `conv21` with a 1x1 kernel, stride 1, padding 1 and groups 1.
23. Add the residual connection.
24. Apply ReLU.
25. Apply `conv24` with a 1x1 kernel, stride 1, padding 1 and groups 1.
26. Apply ReLU.
27. Apply `conv26` with a 3x3 kernel, stride 1, padding 1 and groups 1.
28. Apply ReLU.
29. Apply `conv28` with a 1x1 kernel, stride 1, padding 1 and groups 1.
30. Add the residual connection.
31. Apply ReLU.
32. Compute `pooled`.
33. Apply `conv32` with a 1x1 kernel, stride 1, padding 1 and groups 1.
34. Apply ReLU.
35. Apply `conv34` with a 3x3 kernel, stride 1, padding 1 and groups 1.
36. Apply ReLU.
37. Apply `conv36` with a 1x1 kernel, stride 1, padding 1 and groups 1.
38. Add the residual connection.
39. Apply ReLU.
40. Apply `conv39` with a 1x1 kernel, stride 1, padding 1 and groups 1.
41. Apply ReLU.
42. Apply `conv41` with a 3x3 kernel, stride 1, padding 1 and groups 1.
43. Apply ReLU.
44. Apply `conv43` with a 1x1 kernel, stride 1, padding 1 and groups 1.
45. Add the residual connection.
46. Apply ReLU.
47. Compute `pooled`.
48. Apply `conv47` with a 1x1 kernel, stride 1, padding 1 and groups 1.
49. Apply ReLU.
50. Apply `conv49` with a 3x3 kernel, stride 1, padding 1 and groups 1.
51. Apply ReLU.
52. Apply `conv51` with a 1x1 kernel, stride 1, padding 1 and groups 1.
53. Add the residual connection.
54. Apply ReLU.
55. Apply `conv54` with a 1x1 kernel, stride 1, padding 1 and groups 1.
56. Apply ReLU.
57. Apply `conv56` with a 3x3 kernel, stride 1, padding 1 and groups 1.
58. Apply ReLU.
59. Apply `conv58` with a 1x1 kernel, stride 1, padding 1 and groups 1.
60. Add the residual connection.
61. Apply ReLU.
62. Compute `pooled`.
63. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/10_ResNet101.py)
