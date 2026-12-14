#include "primitives.cuh"

// Exercise 2/28: 28_BMM_InstanceNorm_Sum_ResidualAdd_Multiply (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 2048 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* y = static_cast<const float*>(inputs[1].data);  // [2, 1024]
    const auto* bmm_weight = static_cast<const float*>(inputs[2].data);  // [1024, 128]
    const auto* bmm_bias = static_cast<const float*>(inputs[3].data);  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 6144 * sizeof(float), stream) != cudaSuccess) return;

    // addmm
    auto* linear_out = scratch + 0;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = bmm_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * bmm_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // native_batch_norm
    auto* batch_norm_out = scratch + 2048;
    parallel_for(2048, stream, [=] __device__ (int i) {
        batch_norm_out[i] = normalize(linear_out + i / 1024 * 1024, 1024, i % 1024, 1e-05f);
    });

    // add
    auto* add_out = scratch + 4096;
    parallel_for(2048, stream, [=] __device__ (int i) {
        add_out[i] = batch_norm_out[i] + y[i];
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = add_out[i] * y[i];
    });
    cudaFreeAsync(scratch, stream);
}
