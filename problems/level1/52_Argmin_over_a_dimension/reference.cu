#include "primitives.cuh"

// Problem 1/52: 52_Argmin_over_a_dimension
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 66 ||
        inputs[0].count != 2112) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 32, 33]

    // argmin
    auto out = batch_view<int64_t>(output);
    batch.parallel_for(66, stream, [=] __device__ (int i) {
        out[i] = reduce(x + i / 33 * 1056 + i % 33, 32, 33, Reduce::ArgMin);
    });
}
