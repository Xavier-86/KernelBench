#include "primitives.cuh"

// Exercise 2/21: 21_Conv2d_Add_Scale_Sigmoid_GroupNorm (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 6400 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 32 ||
        inputs[2].count != 32 ||
        inputs[3].count != 2304 ||
        inputs[4].count != 32 ||
        inputs[5].count != 32 ||
        inputs[6].count != 32) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 12, 12]
    const auto* bias = static_cast<const float*>(inputs[1].data);  // [32, 1, 1]
    const auto* scale = static_cast<const float*>(inputs[2].data);  // [32, 1, 1]
    const auto* conv_weight = static_cast<const float*>(inputs[3].data);  // [32, 8, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[4].data);  // [32]
    const auto* group_norm_weight = static_cast<const float*>(inputs[5].data);  // [32]
    const auto* group_norm_bias = static_cast<const float*>(inputs[6].data);  // [32]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 25600 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(6400, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 32, 1, false);
    });

    // add
    auto* add_out = scratch + 6400;
    parallel_for(6400, stream, [=] __device__ (int i) {
        add_out[i] = convolution_out[i] + bias[i / 100 % 32];
    });

    // mul
    auto* mul_out = scratch + 12800;
    parallel_for(6400, stream, [=] __device__ (int i) {
        mul_out[i] = add_out[i] * scale[i / 100 % 32];
    });

    // sigmoid
    auto* sigmoid_out = scratch + 19200;
    parallel_for(6400, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(mul_out[i]);
    });

    // native_group_norm
    auto* out = static_cast<float*>(output.data);
    parallel_for(6400, stream, [=] __device__ (int i) {
        out[i] = normalize(sigmoid_out + i / 400 * 400, 400, i % 400, 1e-05f) * group_norm_weight[i / 100 % 32] + group_norm_bias[i / 100 % 32];
    });
    cudaFreeAsync(scratch, stream);
}
