#include "primitives.cuh"

// Exercise 2/3: 3_ConvTranspose3d_Sum_LayerNorm_AvgPool_GELU (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 589824 ||
        inputs[0].count != 294912 ||
        inputs[1].count != 1 ||
        inputs[2].count != 55296 ||
        inputs[3].count != 64 ||
        inputs[4].count != 64 ||
        inputs[5].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 32, 12, 12, 32]
    const auto* sum_weight = static_cast<const float*>(inputs[1].data);  // []
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[2].data);  // [32, 64, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[3].data);  // [64]
    const auto* norm_weight = static_cast<const float*>(inputs[4].data);  // [64]
    const auto* norm_bias = static_cast<const float*>(inputs[5].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 14745600 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(4718592, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 32}, {24, 24, 64}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    32, 64, 1, true);
    });

    // add
    auto* add_out = scratch + 4718592;
    parallel_for(4718592, stream, [=] __device__ (int i) {
        add_out[i] = convolution_out[i] + sum_weight[0];
    });

    // native_layer_norm
    auto* layer_norm_out = scratch + 9437184;
    parallel_for(4718592, stream, [=] __device__ (int i) {
        layer_norm_out[i] = normalize(add_out + i / 64 * 64, 64, i % 64, 1e-05f) * norm_weight[i % 64] + norm_bias[i % 64];
    });

    // avg_pool3d
    auto* avg_pool3d_out = scratch + 14155776;
    parallel_for(589824, stream, [=] __device__ (int i) {
        avg_pool3d_out[i] = pool(i, layer_norm_out, Window{{24, 24, 64}, {12, 12, 32}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, true);
    });

    // gelu
    auto* out = static_cast<float*>(output.data);
    parallel_for(589824, stream, [=] __device__ (int i) {
        out[i] = gelu(avg_pool3d_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
