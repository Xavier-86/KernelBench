#include "group_norm.cuh"
#include "primitives.cuh"

// Exercise 2/61: 61_ConvTranspose3d_ReLU_GroupNorm (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 702464 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 221184 ||
        inputs[2].count != 128 ||
        inputs[3].count != 128) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [64, 128, 3, 3, 3]
    const auto* group_norm_weight = static_cast<const float*>(inputs[2].data);  // [128]
    const auto* group_norm_bias = static_cast<const float*>(inputs[3].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 1404928 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(702464, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, nullptr,
                    Window{{12, 12, 12}, {14, 14, 14}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // relu
    auto* relu_out = scratch + 702464;
    parallel_for(702464, stream, [=] __device__ (int i) {
        relu_out[i] = fmaxf(0.f, convolution_out[i]);
    });

    // native_group_norm
    auto* out = static_cast<float*>(output.data);
    group_norm<<<16, 256, 0, stream>>>(relu_out, out, group_norm_weight, group_norm_bias, 43904, 2744, 128);
    cudaFreeAsync(scratch, stream);
}
