# 1/76 conv standard 1D dilated strided

Performs a standard 1D convolution operation with asymmetric input and a square kernel, potentially dilated and strided.

Args:
    in_channels (int): Number of channels in the input tensor.
    out_channels (int): Number of channels produced by the convolution.
    kernel_size (int): Size of the square convolution kernel.
    stride (int, optional): Stride of the convolution. Defaults to 1.
    dilation (int, optional): Spacing between kernel elements. Defaults to 1.
    bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.

[Original KernelBench exercise](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/76_conv_standard_1D_dilated_strided__.py)
