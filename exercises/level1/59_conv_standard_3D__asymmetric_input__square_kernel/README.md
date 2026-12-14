# 1/59 conv standard 3D  asymmetric input  square kernel

Performs a standard 3D convolution operation with an asymmetric input and a square kernel.

Args:
    in_channels (int): Number of channels in the input tensor.
    out_channels (int): Number of channels produced by the convolution.
    kernel_size (int): Size of the square convolution kernel (kernel_size x kernel_size).
    stride (int, optional): Stride of the convolution. Defaults to 1.
    padding (int, optional): Padding applied to the input. Defaults to 0.
    dilation (int, optional): Spacing between kernel elements. Defaults to 1.
    groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
    bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.

[Original KernelBench exercise](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/59_conv_standard_3D__asymmetric_input__square_kernel.py)
