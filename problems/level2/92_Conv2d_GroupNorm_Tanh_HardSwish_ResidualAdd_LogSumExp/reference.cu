#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/92: 92_Conv2d_GroupNorm_Tanh_HardSwish_ResidualAdd_LogSumExp
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 200 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 4608 ||
        inputs[2].count != 64 ||
        inputs[3].count != 64 ||
        inputs[4].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [64, 8, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [64]
    auto group_norm_weight = batch_view<const float>(inputs[3]);  // [64]
    auto group_norm_bias = batch_view<const float>(inputs[4]);  // [64]
    BatchScratch scratch(64000, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // native_group_norm
    auto group_norm_out = scratch.view(12800);
    group_norm<<<batch.grid(32), 256, 0, stream>>>(
        convolution_out, group_norm_out, group_norm_weight, group_norm_bias, 400, 100, 64);

    // tanh
    auto tanh_out = scratch.view(25600);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(group_norm_out[i]);
    });

    // hardswish
    auto hardswish_out = scratch.view(38400);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        hardswish_out[i] = tanh_out[i] * fminf(1.f, fmaxf(0.f, (tanh_out[i] + 3.f) / 6.f));
    });

    // add
    auto add_out = scratch.view(51200);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        add_out[i] = convolution_out[i] + hardswish_out[i];
    });

    // logsumexp
    auto out = batch_view<float>(output);
    batch.parallel_for(200, stream, [=] __device__ (int i) {
        out[i] = reduce(add_out + i / 100 * 6400 + i % 100, 64, 100, Reduce::LogSumExp);
    });
}
