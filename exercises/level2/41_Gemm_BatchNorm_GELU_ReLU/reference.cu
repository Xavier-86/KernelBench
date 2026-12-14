#include "primitives.cuh"

// Exercise 2/41: 41_Gemm_BatchNorm_GELU_ReLU (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024 ||
        inputs[5].count != 1024 ||
        inputs[6].count != 1024 ||
        inputs[7].count != 1) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* gemm_weight = static_cast<const float*>(inputs[1].data);  // [1024, 128]
    const auto* gemm_bias = static_cast<const float*>(inputs[2].data);  // [1024]
    const auto* batch_norm_weight = static_cast<const float*>(inputs[3].data);  // [1024]
    const auto* batch_norm_bias = static_cast<const float*>(inputs[4].data);  // [1024]
    const auto* batch_norm_running_mean = static_cast<const float*>(inputs[5].data);  // [1024]
    const auto* batch_norm_running_var = static_cast<const float*>(inputs[6].data);  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 6144 * sizeof(float), stream) != cudaSuccess) return;

    // addmm
    auto* linear_out = scratch + 0;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = gemm_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * gemm_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // native_batch_norm
    auto* batch_norm_out = scratch + 2048;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int c = i / 1 % 1024;
        batch_norm_out[i] = (linear_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
    });

    // gelu
    auto* gelu_out = scratch + 4096;
    parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(batch_norm_out[i]);
    });

    // relu
    auto* out = static_cast<float*>(output.data);
    parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = fmaxf(0.f, gelu_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
