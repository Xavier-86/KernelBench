#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/28: 28_BMM_InstanceNorm_Sum_ResidualAdd_Multiply
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 2048 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto y = batch_view<const float>(inputs[1]);  // [2, 1024]
    auto bmm_weight = batch_view<const float>(inputs[2]);  // [1024, 128]
    auto bmm_bias = batch_view<const float>(inputs[3]);  // [1024]
    BatchScratch scratch(6144, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = bmm_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * bmm_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // native_batch_norm
    auto batch_norm_out = scratch.view(2048);
    group_norm<<<batch.grid(2), 256, 0, stream>>>(
        linear_out, batch_norm_out, {}, {}, 1024, 1, 1);

    // add
    auto add_out = scratch.view(4096);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        add_out[i] = batch_norm_out[i] + y[i];
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = add_out[i] * y[i];
    });
}
