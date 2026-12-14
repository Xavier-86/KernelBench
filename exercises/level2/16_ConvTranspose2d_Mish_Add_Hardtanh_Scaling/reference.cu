#include "primitives.cuh"

// Exercise 2/16: 16_ConvTranspose2d_Mish_Add_Hardtanh_Scaling (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 73728 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 36864 ||
        inputs[2].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [64, 64, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 294912 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(73728, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 24, 24}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 64, 1, true);
    });

    // mish
    auto* mish_out = scratch + 73728;
    parallel_for(73728, stream, [=] __device__ (int i) {
        mish_out[i] = convolution_out[i] * tanhf(softplus(convolution_out[i]));
    });

    // add
    auto* add_out = scratch + 147456;
    parallel_for(73728, stream, [=] __device__ (int i) {
        add_out[i] = mish_out[i] + 0.5f;
    });

    // hardtanh
    auto* hardtanh_out = scratch + 221184;
    parallel_for(73728, stream, [=] __device__ (int i) {
        hardtanh_out[i] = fminf(1.0f, fmaxf(-1.0f, add_out[i]));
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(73728, stream, [=] __device__ (int i) {
        out[i] = hardtanh_out[i] * 2.0f;
    });
    cudaFreeAsync(scratch, stream);
}
