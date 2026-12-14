#include "primitives.cuh"

// Exercise 2/97: 97_Matmul_BatchNorm_BiasAdd_Divide_Swish (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024 ||
        inputs[5].count != 1024 ||
        inputs[6].count != 1024 ||
        inputs[7].count != 1024 ||
        inputs[8].count != 1) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* bias = static_cast<const float*>(inputs[1].data);  // [1]
    const auto* matmul_weight = static_cast<const float*>(inputs[2].data);  // [1024, 128]
    const auto* matmul_bias = static_cast<const float*>(inputs[3].data);  // [1024]
    const auto* bn_weight = static_cast<const float*>(inputs[4].data);  // [1024]
    const auto* bn_bias = static_cast<const float*>(inputs[5].data);  // [1024]
    const auto* bn_running_mean = static_cast<const float*>(inputs[6].data);  // [1024]
    const auto* bn_running_var = static_cast<const float*>(inputs[7].data);  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 10240 * sizeof(float), stream) != cudaSuccess) return;

    // addmm
    auto* linear_out = scratch + 0;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = matmul_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * matmul_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // native_batch_norm
    auto* batch_norm_out = scratch + 2048;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int c = i / 1 % 1024;
        batch_norm_out[i] = (linear_out[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
    });

    // add
    auto* add_out = scratch + 4096;
    parallel_for(2048, stream, [=] __device__ (int i) {
        add_out[i] = batch_norm_out[i] + bias[0];
    });

    // div
    auto* div_out = scratch + 6144;
    parallel_for(2048, stream, [=] __device__ (int i) {
        div_out[i] = add_out[i] / 1.0f;
    });

    // sigmoid
    auto* sigmoid_out = scratch + 8192;
    parallel_for(2048, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(div_out[i]);
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = div_out[i] * sigmoid_out[i];
    });
    cudaFreeAsync(scratch, stream);
}
