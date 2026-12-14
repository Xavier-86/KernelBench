# 1/73 conv transposed 3D asymmetric input square kernel  strided padded  grouped

Performs a 3D transposed convolution operation with asymmetric input and square kernel.
The input is padded before the convolution.

Args:
    in_channels (int): Number of channels in the input tensor.
    out_channels (int): Number of channels produced by the convolution.
    kernel_size (int): Size of the square convolution kernel.
    stride (int, optional): Stride of the convolution. Defaults to 1.
    padding (int, optional): Padding applied to the input. Defaults to 0.
    groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
    bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.

[Original KernelBench exercise](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/73_conv_transposed_3D_asymmetric_input_square_kernel__strided_padded__grouped.py)
