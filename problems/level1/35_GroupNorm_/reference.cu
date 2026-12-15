#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 1/35: 35_GroupNorm_
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 33792 ||
        inputs[0].count != 33792 ||
        inputs[1].count != 16 ||
        inputs[2].count != 16) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 16, 32, 33]
    auto gn_weight = batch_view<const float>(inputs[1]);  // [16]
    auto gn_bias = batch_view<const float>(inputs[2]);  // [16]

    // native_group_norm
    auto out = batch_view<float>(output);
    group_norm<<<batch.grid(16), 256, 0, stream>>>(
        x, out, gn_weight, gn_bias, 2112, 1056, 16);
}
