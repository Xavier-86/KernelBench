# 1/84 conv depthwise 2D asymmetric input square kernel

Performs a depthwise 2D convolution with asymmetric input and square kernel.

Args:
    in_channels (int): Number of channels in the input tensor.
    out_channels (int): Number of channels produced by the convolution.
    kernel_size (int): Size of the square convolution kernel.
    stride (int, optional): Stride of the convolution. Defaults to 1.
    padding (int, optional): Padding applied to the input. Defaults to 0.
    bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.

[Original KernelBench exercise](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/84_conv_depthwise_2D_asymmetric_input_square_kernel.py)
