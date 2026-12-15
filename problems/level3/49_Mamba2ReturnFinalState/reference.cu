#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto signal = batch_view<const float>(inputs[0]);
    auto decay = batch_view<const float>(inputs[1]);
    auto input_map = batch_view<const float>(inputs[2]);

    auto scan_0 = batch_view<float>(output);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        int batch = i / 32, last = 15, head = i / 16 % 2, feature = i / 4 % 4;
        float state[4] = {};
        for (int j = 0; j <= last; ++j) {
            int row = (batch * 16 + j) * 2 + head;
            for (int k = 0; k < 4; ++k)
                state[k] = expf(decay[row]) * state[k] + signal[row * 4 + feature] * input_map[row * 4 + k];
        }
        scan_0[i] = state[i % 4];
    });
}
