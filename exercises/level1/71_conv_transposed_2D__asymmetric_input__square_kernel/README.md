# 1/71 conv transposed 2D  asymmetric input  square kernel

Performs a transposed 2D convolution with asymmetric input and a square kernel.

Args:
    in_channels (int): Number of channels in the input tensor.
    out_channels (int): Number of channels produced by the convolution.
    kernel_size (int): Size of the square convolution kernel.
    stride (int, optional): Stride of the convolution. Defaults to 1.
    padding (int, optional): Padding applied to the input. Defaults to 0.
    output_padding (int, optional): Additional size added to one side of the output shape. Defaults to 0.
    groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
    bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.

[Original KernelBench exercise](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/71_conv_transposed_2D__asymmetric_input__square_kernel.py)
