# 2/13 ConvTranspose3d Mean Add Softmax Tanh Scaling

Model that performs a series of operations:
1. Transposed 3D convolution
2. Mean pooling (across depth)
3. Addition
4. Softmax (across channels)
5. Tanh activation
6. Scaling

[Original KernelBench exercise](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level2/13_ConvTranspose3d_Mean_Add_Softmax_Tanh_Scaling.py)
