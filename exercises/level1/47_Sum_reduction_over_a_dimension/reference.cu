#include "exercise.cuh"

// Sum over the row dimension. Adjacent threads read adjacent columns.
__global__ void sum_rows(const float* x, float* y, int rows, int cols, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t base = (i / cols) * rows * cols + i % cols;
    float sum = 0;
    for (int r = 0; r < rows; ++r) sum += x[base + int64_t(r) * cols];
    y[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    auto x = inputs[0];
    sum_rows<<<(output.count + 255) / 256, 256, 0, stream>>>(
        x.fp32(), output.fp32(), x.shape[1], x.shape[2], output.count);
}
