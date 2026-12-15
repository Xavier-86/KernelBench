#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto signal = batch_view<const float>(inputs[0]);
    auto decay = batch_view<const float>(inputs[1]);
    auto input_map = batch_view<const float>(inputs[2]);
    auto output_map = batch_view<const float>(inputs[3]);

    auto scan_0 = batch_view<float>(output);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        int batch = i / 128, last = i / 8 % 16, head = i / 4 % 2, feature = i % 4;
        float state[4] = {};
        for (int j = 0; j <= last; ++j) {
            int row = (batch * 16 + j) * 2 + head;
            for (int k = 0; k < 4; ++k)
                state[k] = expf(decay[row]) * state[k] + signal[row * 4 + feature] * input_map[row * 4 + k];
        }
        float sum = 0;
        for (int k = 0; k < 4; ++k) sum += state[k] * output_map[((batch * 16 + last) * 2 + head) * 4 + k];
        scan_0[i] = sum;
    });
}
