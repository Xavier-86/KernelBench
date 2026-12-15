#include "primitives.cuh"

// Problem 1/36: 36_RMSNorm_
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 33792 ||
        inputs[0].count != 33792) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 16, 32, 33]
    BatchScratch scratch(40128, batch, stream);
    if (!scratch.data) return;

    // pow
    auto pow_out = scratch.view(0);
    batch.parallel_for(33792, stream, [=] __device__ (int i) {
        pow_out[i] = powf(x[i], 2.0f);
    });

    // mean
    auto mean_out = scratch.view(33792);
    batch.parallel_for(2112, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(pow_out + i / 1056 * 16896 + i % 1056, 16, 1056, Reduce::Mean);
    });

    // add
    auto add_out = scratch.view(35904);
    batch.parallel_for(2112, stream, [=] __device__ (int i) {
        add_out[i] = mean_out[i] + 1e-05f;
    });

    // sqrt
    auto sqrt_out = scratch.view(38016);
    batch.parallel_for(2112, stream, [=] __device__ (int i) {
        sqrt_out[i] = sqrtf(add_out[i]);
    });

    // div
    auto out = batch_view<float>(output);
    batch.parallel_for(33792, stream, [=] __device__ (int i) {
        out[i] = x[i] / sqrt_out[i / 16896 * 1056 + i % 1056];
    });
}
