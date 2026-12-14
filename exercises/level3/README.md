# Level 3: Compact models and blocks

Select a local exercise to see the exact inputs, parameter order and computation. Each reference uses two deterministic test cases with local weights. The upstream configurations are provided for context.

| Exercise | First input | Output | Reference |
| --- | --- | --- | --- |
| [3/1 MLP](1_MLP/README.md) | [4, 32] | [4, 8] | [CUDA](1_MLP/reference.cu) |
| [3/2 ShallowWideMLP](2_ShallowWideMLP/README.md) | [4, 32] | [4, 8] | [CUDA](2_ShallowWideMLP/reference.cu) |
| [3/3 DeepNarrowMLP](3_DeepNarrowMLP/README.md) | [4, 32] | [4, 8] | [CUDA](3_DeepNarrowMLP/reference.cu) |
| [3/4 LeNet5](4_LeNet5/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](4_LeNet5/reference.cu) |
| [3/5 AlexNet](5_AlexNet/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](5_AlexNet/reference.cu) |
| [3/6 GoogleNetInceptionModule](6_GoogleNetInceptionModule/README.md) | [2, 3, 16, 16] | [2, 16, 16, 16] | [CUDA](6_GoogleNetInceptionModule/reference.cu) |
| [3/7 GoogleNetInceptionV1](7_GoogleNetInceptionV1/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](7_GoogleNetInceptionV1/reference.cu) |
| [3/8 ResNetBasicBlock](8_ResNetBasicBlock/README.md) | [2, 3, 16, 16] | [2, 8, 16, 16] | [CUDA](8_ResNetBasicBlock/reference.cu) |
| [3/9 ResNet18](9_ResNet18/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](9_ResNet18/reference.cu) |
| [3/10 ResNet101](10_ResNet101/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](10_ResNet101/reference.cu) |
| [3/11 VGG16](11_VGG16/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](11_VGG16/reference.cu) |
| [3/12 VGG19](12_VGG19/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](12_VGG19/reference.cu) |
| [3/13 DenseNet121TransitionLayer](13_DenseNet121TransitionLayer/README.md) | [2, 3, 16, 16] | [2, 4, 8, 8] | [CUDA](13_DenseNet121TransitionLayer/reference.cu) |
| [3/14 DenseNet121DenseBlock](14_DenseNet121DenseBlock/README.md) | [2, 3, 16, 16] | [2, 20, 16, 16] | [CUDA](14_DenseNet121DenseBlock/reference.cu) |
| [3/15 DenseNet121](15_DenseNet121/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](15_DenseNet121/reference.cu) |
| [3/16 DenseNet201](16_DenseNet201/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](16_DenseNet201/reference.cu) |
| [3/17 SqueezeNetFireModule](17_SqueezeNetFireModule/README.md) | [2, 3, 16, 16] | [2, 16, 16, 16] | [CUDA](17_SqueezeNetFireModule/reference.cu) |
| [3/18 SqueezeNet](18_SqueezeNet/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](18_SqueezeNet/reference.cu) |
| [3/19 MobileNetV1](19_MobileNetV1/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](19_MobileNetV1/reference.cu) |
| [3/20 MobileNetV2](20_MobileNetV2/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](20_MobileNetV2/reference.cu) |
| [3/21 EfficientNetMBConv](21_EfficientNetMBConv/README.md) | [2, 3, 16, 16] | [2, 8, 16, 16] | [CUDA](21_EfficientNetMBConv/reference.cu) |
| [3/22 EfficientNetB0](22_EfficientNetB0/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](22_EfficientNetB0/reference.cu) |
| [3/23 EfficientNetB1](23_EfficientNetB1/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](23_EfficientNetB1/reference.cu) |
| [3/24 EfficientNetB2](24_EfficientNetB2/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](24_EfficientNetB2/reference.cu) |
| [3/25 ShuffleNetUnit](25_ShuffleNetUnit/README.md) | [2, 3, 16, 16] | [2, 8, 16, 16] | [CUDA](25_ShuffleNetUnit/reference.cu) |
| [3/26 ShuffleNet](26_ShuffleNet/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](26_ShuffleNet/reference.cu) |
| [3/27 RegNet](27_RegNet/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](27_RegNet/reference.cu) |
| [3/28 VisionTransformer](28_VisionTransformer/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](28_VisionTransformer/reference.cu) |
| [3/29 SwinMLP](29_SwinMLP/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](29_SwinMLP/reference.cu) |
| [3/30 SwinTransformerV2](30_SwinTransformerV2/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](30_SwinTransformerV2/reference.cu) |
| [3/31 VisionAttention](31_VisionAttention/README.md) | [2, 3, 16, 16] | [2, 16, 16] | [CUDA](31_VisionAttention/reference.cu) |
| [3/32 ConvolutionalVisionTransformer](32_ConvolutionalVisionTransformer/README.md) | [2, 3, 16, 16] | [2, 10] | [CUDA](32_ConvolutionalVisionTransformer/reference.cu) |
| [3/33 VanillaRNN](33_VanillaRNN/README.md) | [1, 2, 8] | [1, 2, 4] | [CUDA](33_VanillaRNN/reference.cu) |
| [3/34 VanillaRNNHidden](34_VanillaRNNHidden/README.md) | [8, 2, 8] | [8, 2, 4] | [CUDA](34_VanillaRNNHidden/reference.cu) |
| [3/35 LSTM](35_LSTM/README.md) | [8, 2, 8] | [2, 4] | [CUDA](35_LSTM/reference.cu) |
| [3/36 LSTMHn](36_LSTMHn/README.md) | [8, 2, 8] | [1, 2, 8] | [CUDA](36_LSTMHn/reference.cu) |
| [3/37 LSTMCn](37_LSTMCn/README.md) | [8, 2, 8] | [1, 2, 8] | [CUDA](37_LSTMCn/reference.cu) |
| [3/38 LSTMBidirectional](38_LSTMBidirectional/README.md) | [8, 2, 8] | [2, 4] | [CUDA](38_LSTMBidirectional/reference.cu) |
| [3/39 GRU](39_GRU/README.md) | [8, 2, 8] | [8, 2, 8] | [CUDA](39_GRU/reference.cu) |
| [3/40 GRUHidden](40_GRUHidden/README.md) | [8, 2, 8] | [1, 2, 8] | [CUDA](40_GRUHidden/reference.cu) |
| [3/41 GRUBidirectional](41_GRUBidirectional/README.md) | [8, 2, 8] | [8, 2, 16] | [CUDA](41_GRUBidirectional/reference.cu) |
| [3/42 GRUBidirectionalHidden](42_GRUBidirectionalHidden/README.md) | [8, 2, 8] | [2, 2, 8] | [CUDA](42_GRUBidirectionalHidden/reference.cu) |
| [3/43 MinGPTCausalAttention](43_MinGPTCausalAttention/README.md) | [2, 16, 16] | [2, 16, 16] | [CUDA](43_MinGPTCausalAttention/reference.cu) |
| [3/44 MiniGPTBlock](44_MiniGPTBlock/README.md) | [2, 16, 16] | [2, 16, 16] | [CUDA](44_MiniGPTBlock/reference.cu) |
| [3/45 UNetSoftmax](45_UNetSoftmax/README.md) | [2, 3, 16, 16] | [2, 4, 16, 16] | [CUDA](45_UNetSoftmax/reference.cu) |
| [3/46 NetVladWithGhostClusters](46_NetVladWithGhostClusters/README.md) | [2, 12, 8] | [2, 32] | [CUDA](46_NetVladWithGhostClusters/reference.cu) |
| [3/47 NetVladNoGhostClusters](47_NetVladNoGhostClusters/README.md) | [2, 12, 8] | [2, 32] | [CUDA](47_NetVladNoGhostClusters/reference.cu) |
| [3/48 Mamba2ReturnY](48_Mamba2ReturnY/README.md) | [2, 16, 2, 4] | [2, 16, 2, 4] | [CUDA](48_Mamba2ReturnY/reference.cu) |
| [3/49 Mamba2ReturnFinalState](49_Mamba2ReturnFinalState/README.md) | [2, 16, 2, 4] | [2, 2, 4, 4] | [CUDA](49_Mamba2ReturnFinalState/reference.cu) |
| [3/50 ReLUSelfAttention](50_ReLUSelfAttention/README.md) | [2, 16, 16] | [2, 16, 16] | [CUDA](50_ReLUSelfAttention/reference.cu) |

## Upstream configurations

| Exercise | Original configuration |
| --- | --- |
| [3/1 MLP](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/1_MLP.py) | `batch_size=128`, `input_size=16384`, `layer_sizes=[16384, 16384]`, `output_size=8192` |
| [3/2 ShallowWideMLP](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/2_ShallowWideMLP.py) | `batch_size=128`, `input_size=16384`, `hidden_layer_sizes=[32768, 32768]`, `output_size=16384` |
| [3/3 DeepNarrowMLP](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/3_DeepNarrowMLP.py) | `batch_size=1024`, `input_size=8192`, `output_size=8192` |
| [3/4 LeNet5](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/4_LeNet5.py) | `batch_size=4096`, `num_classes=20` |
| [3/5 AlexNet](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/5_AlexNet.py) | `batch_size=1024`, `num_classes=1000` |
| [3/6 GoogleNetInceptionModule](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/6_GoogleNetInceptionModule.py) | `in_channels=480`, `out_1x1=192`, `reduce_3x3=96`, `out_3x3=208`, `reduce_5x5=16`, `out_5x5=48`, `pool_proj=64`, `batch_size=10`, `height=224`, `width=224` |
| [3/7 GoogleNetInceptionV1](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/7_GoogleNetInceptionV1.py) | `batch_size=10`, `input_channels=3`, `height=224`, `width=224`, `num_classes=1000` |
| [3/8 ResNetBasicBlock](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/8_ResNetBasicBlock.py) | `in_channels=3`, `out_channels=64`, `stride=1`, `batch_size=10`, `num_classes=1000` |
| [3/9 ResNet18](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/9_ResNet18.py) | `batch_size=2`, `num_classes=1000` |
| [3/10 ResNet101](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/10_ResNet101.py) | `batch_size=10`, `height=224`, `width=224`, `layers=[3, 4, 23, 3]`, `num_classes=1000` |
| [3/11 VGG16](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/11_VGG16.py) | `batch_size=10`, `num_classes=1000` |
| [3/12 VGG19](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/12_VGG19.py) | `batch_size=10`, `num_classes=1000` |
| [3/13 DenseNet121TransitionLayer](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/13_DenseNet121TransitionLayer.py) | `batch_size=128`, `num_input_features=32`, `num_output_features=64` |
| [3/14 DenseNet121DenseBlock](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/14_DenseNet121DenseBlock.py) | `batch_size=10`, `num_layers=6`, `num_input_features=32`, `growth_rate=32` |
| [3/15 DenseNet121](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/15_DenseNet121.py) | `batch_size=10`, `num_classes=10` |
| [3/16 DenseNet201](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/16_DenseNet201.py) | `batch_size=10`, `num_classes=10` |
| [3/17 SqueezeNetFireModule](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/17_SqueezeNetFireModule.py) | `batch_size=128`, `num_input_features=3`, `num_output_features=64`, `squeeze_channels=6`, `expand1x1_channels=64`, `expand3x3_channels=64` |
| [3/18 SqueezeNet](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/18_SqueezeNet.py) | `batch_size=64`, `input_channels=3`, `height=512`, `width=512`, `num_classes=1000` |
| [3/19 MobileNetV1](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/19_MobileNetV1.py) | `batch_size=10`, `input_channels=3`, `height=224`, `width=224`, `num_classes=1000`, `alpha=1.0` |
| [3/20 MobileNetV2](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/20_MobileNetV2.py) | `batch_size=10`, `num_classes=1000` |
| [3/21 EfficientNetMBConv](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/21_EfficientNetMBConv.py) | `batch_size=10`, `in_channels=112`, `out_channels=192`, `kernel_size=5`, `stride=2`, `expand_ratio=6` |
| [3/22 EfficientNetB0](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/22_EfficientNetB0.py) | `batch_size=10`, `num_classes=1000` |
| [3/23 EfficientNetB1](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/23_EfficientNetB1.py) | `batch_size=10`, `input_shape=(3, 240, 240)`, `num_classes=1000` |
| [3/24 EfficientNetB2](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/24_EfficientNetB2.py) | `batch_size=2`, `num_classes=1000` |
| [3/25 ShuffleNetUnit](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/25_ShuffleNetUnit.py) | `batch_size=10`, `input_channels=240`, `out_channels=480`, `groups=3`, `height=224`, `width=224`, `num_classes=1000` |
| [3/26 ShuffleNet](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/26_ShuffleNet.py) | `batch_size=10`, `input_channels=3`, `height=224`, `width=224`, `num_classes=1000` |
| [3/27 RegNet](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/27_RegNet.py) | `batch_size=8`, `input_channels=3`, `stages=3`, `block_widths=[64, 128, 256]`, `output_classes=10` |
| [3/28 VisionTransformer](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/28_VisionTransformer.py) | `image_size=224`, `patch_size=16`, `num_classes=10`, `dim=512`, `depth=6`, `heads=8`, `mlp_dim=2048`, `channels=3`, `dropout=0.0`, `emb_dropout=0.0` |
| [3/29 SwinMLP](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/29_SwinMLP.py) | `batch_size=10`, `image_size=224` |
| [3/30 SwinTransformerV2](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/30_SwinTransformerV2.py) | `batch_size=10`, `image_size=224` |
| [3/31 VisionAttention](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/31_VisionAttention.py) | `embed_dim=128`, `num_heads=4`, `batch_size=2`, `image_height=128`, `image_width=128` |
| [3/32 ConvolutionalVisionTransformer](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/32_ConvolutionalVisionTransformer.py) | `batch_size=10`, `image_size=32`, `embed_dim=128`, `in_channels=3`, `num_heads=4`, `num_classes=1000` |
| [3/33 VanillaRNN](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/33_VanillaRNN.py) | `batch_size=256`, `input_size=16384`, `hidden_size=16384`, `output_size=8192`, `sequence_length=256` |
| [3/34 VanillaRNNHidden](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/34_VanillaRNNHidden.py) | `batch_size=8`, `input_size=1024`, `hidden_size=256`, `output_size=128`, `sequence_length=256` |
| [3/35 LSTM](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/35_LSTM.py) | `batch_size=10`, `sequence_length=512`, `input_size=128`, `hidden_size=256`, `num_layers=6`, `output_size=10`, `dropout=0.0` |
| [3/36 LSTMHn](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/36_LSTMHn.py) | `batch_size=10`, `sequence_length=512`, `input_size=128`, `hidden_size=256`, `num_layers=6`, `output_size=10`, `dropout=0.0` |
| [3/37 LSTMCn](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/37_LSTMCn.py) | `batch_size=10`, `sequence_length=512`, `input_size=128`, `hidden_size=256`, `num_layers=6`, `output_size=10`, `dropout=0.0` |
| [3/38 LSTMBidirectional](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/38_LSTMBidirectional.py) | `batch_size=10`, `sequence_length=512`, `input_size=128`, `hidden_size=256`, `num_layers=6`, `output_size=10`, `dropout=0.0` |
| [3/39 GRU](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/39_GRU.py) | `batch_size=10`, `seq_len=512`, `input_size=128`, `hidden_size=256`, `num_layers=6` |
| [3/40 GRUHidden](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/40_GRUHidden.py) | `batch_size=10`, `seq_len=512`, `input_size=128`, `hidden_size=256`, `num_layers=6` |
| [3/41 GRUBidirectional](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/41_GRUBidirectional.py) | `batch_size=10`, `seq_len=512`, `input_size=128`, `hidden_size=256`, `num_layers=6` |
| [3/42 GRUBidirectionalHidden](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/42_GRUBidirectionalHidden.py) | `batch_size=10`, `seq_len=512`, `input_size=128`, `hidden_size=256`, `num_layers=6` |
| [3/43 MinGPTCausalAttention](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/43_MinGPTCausalAttention.py) | `batch_size=128`, `max_seqlen=1024`, `seq_len=512`, `n_embd=768`, `n_head=8`, `attn_pdrop=0.0`, `resid_pdrop=0.0` |
| [3/44 MiniGPTBlock](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/44_MiniGPTBlock.py) | `batch_size=128`, `max_seqlen=1024`, `seq_len=512`, `n_embd=768`, `n_head=8`, `attn_pdrop=0.0`, `resid_pdrop=0.0` |
| [3/45 UNetSoftmax](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/45_UNetSoftmax.py) | `batch_size=8`, `in_channels=8`, `out_channels=4`, `height=64`, `width=512`, `features=64` |
| [3/46 NetVladWithGhostClusters](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/46_NetVladWithGhostClusters.py) | `batch_size=2048`, `num_features=100`, `num_clusters=32`, `feature_size=512`, `ghost_clusters=16` |
| [3/47 NetVladNoGhostClusters](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/47_NetVladNoGhostClusters.py) | `batch_size=2048`, `num_features=100`, `num_clusters=32`, `feature_size=512`, `ghost_clusters=0` |
| [3/48 Mamba2ReturnY](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/48_Mamba2ReturnY.py) | `batch_size=2048`, `seq_length=128`, `n_heads=8`, `d_head=64`, `d_state=16`, `block_len=64` |
| [3/49 Mamba2ReturnFinalState](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/49_Mamba2ReturnFinalState.py) | `batch_size=2048`, `seq_length=128`, `n_heads=8`, `d_head=64`, `d_state=16`, `block_len=64` |
| [3/50 ReLUSelfAttention](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/50_ReLUSelfAttention.py) | `batch_size=16`, `max_seqlen=1024`, `n_embd=768`, `n_head=12` |
