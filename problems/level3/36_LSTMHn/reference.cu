#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto sequence = batch_view<const float>(inputs[0]);
    auto initial_hidden = batch_view<const float>(inputs[1]);
    auto initial_cell = batch_view<const float>(inputs[2]);
    auto weight_ih = batch_view<const float>(inputs[3]);
    auto weight_hh = batch_view<const float>(inputs[4]);
    auto bias_ih = batch_view<const float>(inputs[5]);
    auto bias_hh = batch_view<const float>(inputs[6]);

    auto lstm_0 = batch_view<float>(output);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        int direction = i / 16, batch = i / 8 % 2, steps = 8;
        int base = (direction * 2 + batch) * 8;
        float hidden[8], next[8];
        float cell[8];
        for (int j = 0; j < 8; ++j) {
            hidden[j] = initial_hidden[base + j];
            cell[j] = initial_cell[base + j];
        }
        for (int step = 0; step < steps; ++step) {
            int time = direction ? 7 - step : step;
            for (int j = 0; j < 8; ++j) {
                float input[4], recurrent[4];
                for (int gate = 0; gate < 4; ++gate) {
                    int row = (direction * 4 + gate) * 8 + j;
                    input[gate] = bias_ih[row];
                    recurrent[gate] = bias_hh[row];
                    for (int k = 0; k < 8; ++k) {
                        input[gate] += sequence[(time * 2 + batch) * 8 + k] * weight_ih[row * 8 + k];
                        recurrent[gate] += hidden[k] * weight_hh[row * 8 + k];
                    }
                }
                float in_gate = sigmoid(input[0] + recurrent[0]);
                float forget = sigmoid(input[1] + recurrent[1]);
                float candidate = tanhf(input[2] + recurrent[2]);
                cell[j] = forget * cell[j] + in_gate * candidate;
                next[j] = sigmoid(input[3] + recurrent[3]) * tanhf(cell[j]);
            }
            for (int j = 0; j < 8; ++j) hidden[j] = next[j];
        }
        lstm_0[i] = hidden[i % 8];
    });
}
