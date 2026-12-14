#include "primitives.cuh"

// Exercise 1/99: 99_TripletMarginLoss (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256 ||
        inputs[2].count != 256) return;
    const auto* anchor = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* positive = static_cast<const float*>(inputs[1].data);  // [2, 128]
    const auto* negative = static_cast<const float*>(inputs[2].data);  // [2, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 1034 * sizeof(float), stream) != cudaSuccess) return;

    // sub
    auto* sub_out = scratch + 0;
    parallel_for(256, stream, [=] __device__ (int i) {
        sub_out[i] = anchor[i] - positive[i];
    });

    // add
    auto* add_out = scratch + 256;
    parallel_for(256, stream, [=] __device__ (int i) {
        add_out[i] = sub_out[i] + 1e-06f;
    });

    // norm
    auto* norm_out = scratch + 512;
    parallel_for(2, stream, [=] __device__ (int i) {
        norm_out[i] = reduce(add_out + i / 1 * 128 + i % 1, 128, 1, Reduce::Norm);
    });

    // sub
    auto* sub_out_2 = scratch + 514;
    parallel_for(256, stream, [=] __device__ (int i) {
        sub_out_2[i] = anchor[i] - negative[i];
    });

    // add
    auto* add_out_2 = scratch + 770;
    parallel_for(256, stream, [=] __device__ (int i) {
        add_out_2[i] = sub_out_2[i] + 1e-06f;
    });

    // norm
    auto* norm_out_2 = scratch + 1026;
    parallel_for(2, stream, [=] __device__ (int i) {
        norm_out_2[i] = reduce(add_out_2 + i / 1 * 128 + i % 1, 128, 1, Reduce::Norm);
    });

    // add
    auto* add_out_3 = scratch + 1028;
    parallel_for(2, stream, [=] __device__ (int i) {
        add_out_3[i] = norm_out[i] + 1.0f;
    });

    // sub
    auto* sub_out_3 = scratch + 1030;
    parallel_for(2, stream, [=] __device__ (int i) {
        sub_out_3[i] = add_out_3[i] - norm_out_2[i];
    });

    // clamp_min
    auto* clamp_min_out = scratch + 1032;
    parallel_for(2, stream, [=] __device__ (int i) {
        clamp_min_out[i] = fminf(3e+38f, fmaxf(0.0f, sub_out_3[i]));
    });

    // mean
    auto* out = static_cast<float*>(output.data);
    parallel_for(1, stream, [=] __device__ (int i) {
        out[i] = reduce(clamp_min_out + i / 1 * 2 + i % 1, 2, 1, Reduce::Mean);
    });
    cudaFreeAsync(scratch, stream);
}
