#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* sequence = inputs[0].fp32();
    const auto* initial_hidden = inputs[1].fp32();
    const auto* weight_ih = inputs[2].fp32();
    const auto* weight_hh = inputs[3].fp32();
    const auto* bias_ih = inputs[4].fp32();
    const auto* bias_hh = inputs[5].fp32();
    const auto* readout_weight = inputs[6].fp32();
    const auto* readout_bias = inputs[7].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 128 * sizeof(float), stream) != cudaSuccess) return;

    float* rnn_0 = scratch + 0;
    parallel_for(128, stream, [=] __device__ (int i) {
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

    float* readout_1 = output.fp32();
    parallel_for(64, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = readout_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += rnn_0[row * 8 + k] * readout_weight[col * 8 + k];
        readout_1[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
