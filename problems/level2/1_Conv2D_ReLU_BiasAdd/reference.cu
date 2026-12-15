#include "problem.cuh"

// Apply NCHW 3x3 convolution with bias, then ReLU and the extra bias.
constexpr int filters_per_thread = 8;

__global__ void fused(const float* x, const float* w, const float* bias,
                      const float* extra, float* y, int channels, int filters,
                      int h, int width) {
    int spatial = blockIdx.x * blockDim.x + threadIdx.x;
    int area = h * width;
    if (spatial >= area) return;
    int col = spatial % width, row = spatial / width;
    int first = blockIdx.y * filters_per_thread;
    int batch = blockIdx.z;

    // Adjacent filters share each input pixel.
    float sum[filters_per_thread];
    #pragma unroll
    for (int j = 0; j < filters_per_thread; ++j)
        sum[j] = first + j < filters ? bias[first + j] : 0.f;
    for (int c = 0; c < channels; ++c) {
        int64_t base = ((int64_t(batch) * channels + c) * (h + 2) + row) * (width + 2) + col;
        for (int r = 0; r < 3; ++r) {
            for (int s = 0; s < 3; ++s) {
                float value = x[base + r * (width + 2) + s];
                #pragma unroll
                for (int j = 0; j < filters_per_thread; ++j) {
                    if (first + j < filters)
                        sum[j] += value * w[((first + j) * channels + c) * 9 + r * 3 + s];
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < filters_per_thread && first + j < filters; ++j) {
        int64_t offset = (int64_t(batch) * filters + first + j) * area + spatial;
        y[offset] = fmaxf(0.f, sum[j]) + extra[first + j];
    }
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    dim3 grid((output.shape[2] * output.shape[3] + 255) / 256,
              (output.shape[1] + filters_per_thread - 1) / filters_per_thread, output.shape[0]);
    fused<<<grid, 256, 0, stream>>>(
        inputs[0].fp32(), inputs[2].fp32(), inputs[3].fp32(), inputs[1].fp32(),
        output.fp32(), inputs[0].shape[1], output.shape[1], output.shape[2],
        output.shape[3]);
}
