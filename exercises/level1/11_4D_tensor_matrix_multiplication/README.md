# 1/11 4D tensor matrix multiplication

Performs 4D tensor-matrix multiplication: 
    C[b, i, j, k] = sum_l A[b, i, j, l] * B[l, k]

Args:
    A (torch.Tensor): Input 4D tensor of shape (b, i, j, l)
    B (torch.Tensor): Input matrix of shape (l, k)

Returns:
    torch.Tensor: Output 4D tensor of shape (b, i, j, k)

[Original KernelBench exercise](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/11_4D_tensor_matrix_multiplication.py)
