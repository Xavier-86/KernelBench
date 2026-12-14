# 1/64 conv transposed 1D

Performs a transposed 1D convolution operation.

Args:
    in_channels (int): Number of channels in the input tensor.
    out_channels (int): Number of channels produced by the convolution.
    kernel_size (int): Size of the convolution kernel.
    stride (int, optional): Stride of the convolution. Defaults to 1.
    padding (int, optional): Padding applied to the input. Defaults to 0.
    output_padding (int, optional): Additional size added to one side of the output shape. Defaults to 0.
    groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
    bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.

[Original KernelBench exercise](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/64_conv_transposed_1D.py)
