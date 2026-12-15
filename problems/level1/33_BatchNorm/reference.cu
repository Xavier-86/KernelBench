#include "primitives.cuh"

// Problem 1/33: 33_BatchNorm
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 33792 ||
        inputs[0].count != 33792 ||
        inputs[1].count != 16 ||
        inputs[2].count != 16 ||
        inputs[3].count != 16 ||
        inputs[4].count != 16 ||
        inputs[5].count != 1) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 16, 32, 33]
    auto bn_weight = batch_view<const float>(inputs[1]);  // [16]
    auto bn_bias = batch_view<const float>(inputs[2]);  // [16]
    auto bn_running_mean = batch_view<const float>(inputs[3]);  // [16]
    auto bn_running_var = batch_view<const float>(inputs[4]);  // [16]

    // cudnn_batch_norm
    auto out = batch_view<float>(output);
    batch.parallel_for(33792, stream, [=] __device__ (int i) {
        int c = i / 1056 % 16;
        out[i] = (x[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
    });
}
