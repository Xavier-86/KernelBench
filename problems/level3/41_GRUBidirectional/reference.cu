#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto sequence = batch_view<const float>(inputs[0]);
    auto initial_hidden = batch_view<const float>(inputs[1]);
    auto weight_ih = batch_view<const float>(inputs[2]);
    auto weight_hh = batch_view<const float>(inputs[3]);
    auto bias_ih = batch_view<const float>(inputs[4]);
    auto bias_hh = batch_view<const float>(inputs[5]);

    auto gru_0 = batch_view<float>(output);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        int direction = i / 8 % 2, batch = i / 16 % 2;
        int position = i / 32;
        int steps = direction ? 8 - position : position + 1;
        int base = (direction * 2 + batch) * 8;
        float hidden[8], next[8];
        for (int j = 0; j < 8; ++j) {
            hidden[j] = initial_hidden[base + j];
        }
        for (int step = 0; step < steps; ++step) {
            int time = direction ? 7 - step : step;
            for (int j = 0; j < 8; ++j) {
                float input[3], recurrent[3];
                for (int gate = 0; gate < 3; ++gate) {
                    int row = (direction * 3 + gate) * 8 + j;
                    input[gate] = bias_ih[row];
                    recurrent[gate] = bias_hh[row];
                    for (int k = 0; k < 8; ++k) {
                        input[gate] += sequence[(time * 2 + batch) * 8 + k] * weight_ih[row * 8 + k];
                        recurrent[gate] += hidden[k] * weight_hh[row * 8 + k];
                    }
                }
                float reset = sigmoid(input[0] + recurrent[0]);
                float update = sigmoid(input[1] + recurrent[1]);
                float candidate = tanhf(input[2] + reset * recurrent[2]);
                next[j] = update * hidden[j] + (1.f - update) * candidate;
            }
            for (int j = 0; j < 8; ++j) hidden[j] = next[j];
        }
        gru_0[i] = hidden[i % 8];
    });
}
