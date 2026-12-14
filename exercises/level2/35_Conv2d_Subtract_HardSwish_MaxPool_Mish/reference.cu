#include "primitives.cuh"

// Exercise 2/35: 35_Conv2d_Subtract_HardSwish_MaxPool_Mish (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 6400 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [128, 64, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 83200 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(25600, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, false);
    });

    // sub
    auto* sub_out = scratch + 25600;
    parallel_for(25600, stream, [=] __device__ (int i) {
        sub_out[i] = convolution_out[i] - 0.5f;
    });

    // hardswish
    auto* hardswish_out = scratch + 51200;
    parallel_for(25600, stream, [=] __device__ (int i) {
        hardswish_out[i] = sub_out[i] * fminf(1.f, fmaxf(0.f, (sub_out[i] + 3.f) / 6.f));
    });

    // max_pool2d_with_indices
    auto* max_pool2d_out = scratch + 76800;
    parallel_for(6400, stream, [=] __device__ (int i) {
        max_pool2d_out[i] = pool(i, hardswish_out, Window{{1, 10, 10}, {1, 5, 5}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // mish
    auto* out = static_cast<float*>(output.data);
    parallel_for(6400, stream, [=] __device__ (int i) {
        out[i] = max_pool2d_out[i] * tanhf(softplus(max_pool2d_out[i]));
    });
    cudaFreeAsync(scratch, stream);
}
