#include "primitives.cuh"

// Exercise 1/33: 33_BatchNorm (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 33792 ||
        inputs[0].count != 33792 ||
        inputs[1].count != 16 ||
        inputs[2].count != 16 ||
        inputs[3].count != 16 ||
        inputs[4].count != 16 ||
        inputs[5].count != 1) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 16, 32, 33]
    const auto* bn_weight = static_cast<const float*>(inputs[1].data);  // [16]
    const auto* bn_bias = static_cast<const float*>(inputs[2].data);  // [16]
    const auto* bn_running_mean = static_cast<const float*>(inputs[3].data);  // [16]
    const auto* bn_running_var = static_cast<const float*>(inputs[4].data);  // [16]

    // cudnn_batch_norm
    auto* out = static_cast<float*>(output.data);
    parallel_for(33792, stream, [=] __device__ (int i) {
        int c = i / 1056 % 16;
        out[i] = (x[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
    });
}
