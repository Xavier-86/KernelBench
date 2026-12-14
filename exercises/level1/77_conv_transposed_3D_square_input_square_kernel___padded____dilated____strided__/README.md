# 1/77 conv transposed 3D square input square kernel   padded    dilated    strided

Performs a 3D transposed convolution operation with square input and square kernel,
and supports padding, dilation, and stride.

Args:
    in_channels (int): Number of channels in the input tensor.
    out_channels (int): Number of channels produced by the convolution.
    kernel_size (int): Size of the convolution kernel (square kernel, so only one value needed).
    stride (int, optional): Stride of the convolution. Defaults to 1.
    padding (int, optional): Padding applied to the input. Defaults to 0.
    dilation (int, optional): Spacing between kernel elements. Defaults to 1.
    bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.

[Original KernelBench exercise](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/77_conv_transposed_3D_square_input_square_kernel___padded____dilated____strided__.py)
