#include "primitives.cuh"

// Problem 2/46: 46_Conv2d_Subtract_Tanh_Subtract_AvgPool
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 6400 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [128, 64, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [128]
    BatchScratch scratch(102400, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, false);
    });

    // sub
    auto sub_out = scratch.view(25600);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        sub_out[i] = convolution_out[i] - 0.5f;
    });

    // tanh
    auto tanh_out = scratch.view(51200);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(sub_out[i]);
    });

    // sub
    auto sub_out_2 = scratch.view(76800);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        sub_out_2[i] = tanh_out[i] - 0.2f;
    });

    // avg_pool2d
    auto out = batch_view<float>(output);
    batch.parallel_for(6400, stream, [=] __device__ (int i) {
        out[i] = pool(i, sub_out_2, Window{{1, 10, 10}, {1, 5, 5}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {1, 1, 1}}, true);
    });
}
