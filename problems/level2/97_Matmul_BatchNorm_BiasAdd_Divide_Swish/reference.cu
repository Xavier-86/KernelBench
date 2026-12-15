#include "primitives.cuh"

// Problem 2/97: 97_Matmul_BatchNorm_BiasAdd_Divide_Swish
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
    auto bias = batch_view<const float>(inputs[1]);  // [1]
    auto matmul_weight = batch_view<const float>(inputs[2]);  // [1024, 128]
    auto matmul_bias = batch_view<const float>(inputs[3]);  // [1024]
    auto bn_weight = batch_view<const float>(inputs[4]);  // [1024]
    auto bn_bias = batch_view<const float>(inputs[5]);  // [1024]
    auto bn_running_mean = batch_view<const float>(inputs[6]);  // [1024]
    auto bn_running_var = batch_view<const float>(inputs[7]);  // [1024]
    BatchScratch scratch(10240, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = matmul_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * matmul_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // native_batch_norm
    auto batch_norm_out = scratch.view(2048);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int c = i / 1 % 1024;
        batch_norm_out[i] = (linear_out[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
    });

    // add
    auto add_out = scratch.view(4096);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        add_out[i] = batch_norm_out[i] + bias[0];
    });

    // div
    auto div_out = scratch.view(6144);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        div_out[i] = add_out[i] / 1.0f;
    });

    // sigmoid
    auto sigmoid_out = scratch.view(8192);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(div_out[i]);
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = div_out[i] * sigmoid_out[i];
    });
}
