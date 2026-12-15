#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto sequence = batch_view<const float>(inputs[0]);
    auto initial_hidden = batch_view<const float>(inputs[1]);
    auto weight_ih = batch_view<const float>(inputs[2]);
    auto weight_hh = batch_view<const float>(inputs[3]);
    auto bias_ih = batch_view<const float>(inputs[4]);
    auto bias_hh = batch_view<const float>(inputs[5]);
    auto readout_weight = batch_view<const float>(inputs[6]);
    auto readout_bias = batch_view<const float>(inputs[7]);

    BatchScratch scratch(128, batch, stream);
    if (!scratch.data) return;

    auto rnn_0 = scratch.view(0);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        int direction = i / 8 % 1, batch = i / 8 % 2;
        int position = i / 16;
        int steps = direction ? 8 - position : position + 1;
        int base = (direction * 2 + batch) * 8;
        float hidden[8], next[8];
        for (int j = 0; j < 8; ++j) {
            hidden[j] = initial_hidden[base + j];
        }
        for (int step = 0; step < steps; ++step) {
            int time = direction ? 7 - step : step;
            for (int j = 0; j < 8; ++j) {
                float input[1], recurrent[1];
                for (int gate = 0; gate < 1; ++gate) {
                    int row = (direction * 1 + gate) * 8 + j;
                    input[gate] = bias_ih[row];
                    recurrent[gate] = bias_hh[row];
                    for (int k = 0; k < 8; ++k) {
                        input[gate] += sequence[(time * 2 + batch) * 8 + k] * weight_ih[row * 8 + k];
                        recurrent[gate] += hidden[k] * weight_hh[row * 8 + k];
                    }
                }
                next[j] = tanhf(input[0] + recurrent[0]);
            }
            for (int j = 0; j < 8; ++j) hidden[j] = next[j];
        }
        rnn_0[i] = hidden[i % 8];
    });

    auto readout_1 = batch_view<float>(output);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = readout_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += rnn_0[row * 8 + k] * readout_weight[col * 8 + k];
        readout_1[i] = sum;
    });
}
