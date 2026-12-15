#include "primitives.cuh"

// Problem 1/99: 99_TripletMarginLoss
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256 ||
        inputs[2].count != 256) return;
    auto anchor = batch_view<const float>(inputs[0]);  // [2, 128]
    auto positive = batch_view<const float>(inputs[1]);  // [2, 128]
    auto negative = batch_view<const float>(inputs[2]);  // [2, 128]
    BatchScratch scratch(1034, batch, stream);
    if (!scratch.data) return;

    // sub
    auto sub_out = scratch.view(0);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        sub_out[i] = anchor[i] - positive[i];
    });

    // add
    auto add_out = scratch.view(256);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        add_out[i] = sub_out[i] + 1e-06f;
    });

    // norm
    auto norm_out = scratch.view(512);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        norm_out[i] = reduce(add_out + i / 1 * 128 + i % 1, 128, 1, Reduce::Norm);
    });

    // sub
    auto sub_out_2 = scratch.view(514);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        sub_out_2[i] = anchor[i] - negative[i];
    });

    // add
    auto add_out_2 = scratch.view(770);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        add_out_2[i] = sub_out_2[i] + 1e-06f;
    });

    // norm
    auto norm_out_2 = scratch.view(1026);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        norm_out_2[i] = reduce(add_out_2 + i / 1 * 128 + i % 1, 128, 1, Reduce::Norm);
    });

    // add
    auto add_out_3 = scratch.view(1028);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        add_out_3[i] = norm_out[i] + 1.0f;
    });

    // sub
    auto sub_out_3 = scratch.view(1030);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        sub_out_3[i] = add_out_3[i] - norm_out_2[i];
    });

    // clamp_min
    auto clamp_min_out = scratch.view(1032);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        clamp_min_out[i] = fminf(3e+38f, fmaxf(0.0f, sub_out_3[i]));
    });

    // mean
    auto out = batch_view<float>(output);
    batch.parallel_for(1, stream, [=] __device__ (int i) {
        out[i] = reduce(clamp_min_out + i / 1 * 2 + i % 1, 2, 1, Reduce::Mean);
    });
}
