#include "problem.cuh"

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void lstm_0_kernel(
    const float* sequence,
    const float* initial_hidden,
    const float* initial_cell,
    const float* weight_ih,
    const float* weight_hh,
    const float* bias_ih,
    const float* bias_hh,
    float* lstm_0) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    sequence += instance * 128;
    initial_hidden += instance * 16;
    initial_cell += instance * 16;
    weight_ih += instance * 256;
    weight_hh += instance * 256;
    bias_ih += instance * 32;
    bias_hh += instance * 32;
    lstm_0 += instance * 16;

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
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* sequence = inputs[0].fp32();
    const float* initial_hidden = inputs[1].fp32();
    const float* initial_cell = inputs[2].fp32();
    const float* weight_ih = inputs[3].fp32();
    const float* weight_hh = inputs[4].fp32();
    const float* bias_ih = inputs[5].fp32();
    const float* bias_hh = inputs[6].fp32();

    float* lstm_0 = output.fp32();
    lstm_0_kernel<<<instances, 32, 0, stream>>>(
        sequence, initial_hidden, initial_cell, weight_ih, weight_hh, bias_ih, bias_hh, lstm_0);
}
