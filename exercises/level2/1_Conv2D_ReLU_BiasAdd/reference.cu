#include "exercise.cuh"

// Apply NCHW 3x3 convolution with bias, then ReLU and the extra bias.
__global__ void fused(const float* x, const float* w, const float* bias,
                      const float* extra, float* y, int channels, int filters,
                      int h, int width, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int col = i % width, row = i / width % h;
    int64_t plane = i / width / h;
    int f = plane % filters;
    int batch = plane / filters;
    float sum = bias[f];
    for (int c = 0; c < channels; ++c) {
        int64_t base = ((int64_t(batch) * channels + c) * (h + 2) + row) * (width + 2) + col;
        for (int r = 0; r < 3; ++r)
            for (int s = 0; s < 3; ++s)
                sum += x[base + r * (width + 2) + s] * w[(f * channels + c) * 9 + r * 3 + s];
    }
    y[i] = fmaxf(0.f, sum) + extra[f];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    fused<<<(output.count + 255) / 256, 256, 0, stream>>>(
        inputs[0].fp32(), inputs[2].fp32(), inputs[3].fp32(), inputs[1].fp32(),
        output.fp32(), inputs[0].shape[1], output.shape[1], output.shape[2],
        output.shape[3], output.count);
}
