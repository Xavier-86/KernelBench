# 1/63 conv standard 2D  square input  square kernel

Performs a standard 2D convolution operation with a square input and square kernel.

Args:
    in_channels (int): Number of channels in the input tensor.
    out_channels (int): Number of channels produced by the convolution.
    kernel_size (int): Size of the square convolution kernel.
    stride (int, optional): Stride of the convolution. Defaults to 1.
    padding (int, optional): Padding applied to the input. Defaults to 0.
    dilation (int, optional): Spacing between kernel elements. Defaults to 1.
    groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
    bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.

[Original KernelBench exercise](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/63_conv_standard_2D__square_input__square_kernel.py)
