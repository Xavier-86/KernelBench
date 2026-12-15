#include "row_softmax.cuh"
#include "primitives.cuh"

// Problem 1/95: 95_CrossEntropyLoss
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 2) return;
    auto predictions = batch_view<const float>(inputs[0]);  // [2, 128]
    auto targets = batch_view<const int64_t>(inputs[1]);  // [2]
    BatchScratch scratch(256, batch, stream);
    if (!scratch.data) return;

    // _log_softmax
    auto log_softmax_out = scratch.view(0);
    row_softmax<true><<<batch.grid(2), 256, 0, stream>>>(predictions, log_softmax_out, 128);

    // nll_loss_forward
    auto out = batch_view<float>(output);
    batch.parallel_for(1, stream, [=] __device__ (int i) {
        out[i] = -0.5f * (log_softmax_out[targets[0]] + log_softmax_out[128 + targets[1]]);
    });
}
