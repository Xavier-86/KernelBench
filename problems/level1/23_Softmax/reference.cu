#include "row_softmax.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    row_softmax<false><<<output.shape[0], 256, 0, stream>>>(
        batch_view<const float>(inputs[0]), batch_view<float>(output), output.shape[1]);
}
