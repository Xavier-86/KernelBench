#include "row_softmax.cuh"
#include "primitives.cuh"

// Problem 2/84: 84_Gemm_BatchNorm_Scaling_Softmax
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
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
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto scale = batch_view<const float>(inputs[1]);  // [1]
    auto gemm_weight = batch_view<const float>(inputs[2]);  // [1024, 128]
    auto gemm_bias = batch_view<const float>(inputs[3]);  // [1024]
    auto bn_weight = batch_view<const float>(inputs[4]);  // [1024]
    auto bn_bias = batch_view<const float>(inputs[5]);  // [1024]
    auto bn_running_mean = batch_view<const float>(inputs[6]);  // [1024]
    auto bn_running_var = batch_view<const float>(inputs[7]);  // [1024]
    BatchScratch scratch(6144, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = gemm_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * gemm_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // native_batch_norm
    auto batch_norm_out = scratch.view(2048);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int c = i / 1 % 1024;
        batch_norm_out[i] = (linear_out[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
    });

    // mul
    auto mul_out = scratch.view(4096);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        mul_out[i] = scale[0] * batch_norm_out[i];
    });

    // _softmax
    auto out = batch_view<float>(output);
    row_softmax<false><<<batch.grid(2), 256, 0, stream>>>(mul_out, out, 1024);
}
