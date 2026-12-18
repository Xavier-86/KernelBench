# Level 3 — Compact models and blocks

Implement the forward pass for each independent instance in CUDA. Each row shows the primary input and the required output. The individual problem statements list all additional tensors in argument order, including weights and biases.

| Problem | Primary input | Output |
| --- | --- | --- |
| 3/1 MLP | `features` float32 `[4, 32]` | float32 `[4, 8]` |
| 3/2 ShallowWideMLP | `features` float32 `[4, 32]` | float32 `[4, 8]` |
| 3/3 DeepNarrowMLP | `features` float32 `[4, 32]` | float32 `[4, 8]` |
| 3/4 LeNet5 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/5 AlexNet | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/6 GoogleNetInceptionModule | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 16, 16, 16]` |
| 3/7 GoogleNetInceptionV1 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/8 ResNetBasicBlock | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 8, 16, 16]` |
| 3/9 ResNet18 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/10 ResNet101 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/11 VGG16 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/12 VGG19 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/13 DenseNet121TransitionLayer | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 4, 8, 8]` |
| 3/14 DenseNet121DenseBlock | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 20, 16, 16]` |
| 3/15 DenseNet121 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/16 DenseNet201 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/17 SqueezeNetFireModule | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 16, 16, 16]` |
| 3/18 SqueezeNet | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/19 MobileNetV1 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/20 MobileNetV2 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/21 EfficientNetMBConv | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 8, 16, 16]` |
| 3/22 EfficientNetB0 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/23 EfficientNetB1 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/24 EfficientNetB2 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/25 ShuffleNetUnit | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 8, 16, 16]` |
| 3/26 ShuffleNet | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/27 RegNet | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/28 VisionTransformer | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/29 SwinMLP | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/30 SwinTransformerV2 | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/31 VisionAttention | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 16, 16]` |
| 3/32 ConvolutionalVisionTransformer | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 10]` |
| 3/33 VanillaRNN | `sequence` float32 `[1, 2, 8]` | float32 `[1, 2, 4]` |
| 3/34 VanillaRNNHidden | `sequence` float32 `[8, 2, 8]` | float32 `[8, 2, 4]` |
| 3/35 LSTM | `sequence` float32 `[8, 2, 8]` | float32 `[2, 4]` |
| 3/36 LSTMHn | `sequence` float32 `[8, 2, 8]` | float32 `[1, 2, 8]` |
| 3/37 LSTMCn | `sequence` float32 `[8, 2, 8]` | float32 `[1, 2, 8]` |
| 3/38 LSTMBidirectional | `sequence` float32 `[8, 2, 8]` | float32 `[2, 4]` |
| 3/39 GRU | `sequence` float32 `[8, 2, 8]` | float32 `[8, 2, 8]` |
| 3/40 GRUHidden | `sequence` float32 `[8, 2, 8]` | float32 `[1, 2, 8]` |
| 3/41 GRUBidirectional | `sequence` float32 `[8, 2, 8]` | float32 `[8, 2, 16]` |
| 3/42 GRUBidirectionalHidden | `sequence` float32 `[8, 2, 8]` | float32 `[2, 2, 8]` |
| 3/43 MinGPTCausalAttention | `tokens` float32 `[2, 16, 16]` | float32 `[2, 16, 16]` |
| 3/44 MiniGPTBlock | `tokens` float32 `[2, 16, 16]` | float32 `[2, 16, 16]` |
| 3/45 UNetSoftmax | `image` float32 `[2, 3, 16, 16]` | float32 `[2, 4, 16, 16]` |
| 3/46 NetVladWithGhostClusters | `descriptors` float32 `[2, 12, 8]` | float32 `[2, 32]` |
| 3/47 NetVladNoGhostClusters | `descriptors` float32 `[2, 12, 8]` | float32 `[2, 32]` |
| 3/48 Mamba2ReturnY | `signal` float32 `[2, 16, 2, 4]` | float32 `[2, 16, 2, 4]` |
| 3/49 Mamba2ReturnFinalState | `signal` float32 `[2, 16, 2, 4]` | float32 `[2, 2, 4, 4]` |
| 3/50 ReLUSelfAttention | `tokens` float32 `[2, 16, 16]` | float32 `[2, 16, 16]` |
