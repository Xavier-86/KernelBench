#include "problem.cuh"

__global__ void rnn_0_kernel(
    const float* sequence,
    const float* initial_hidden,
    const float* weight_ih,
    const float* weight_hh,
    const float* bias_ih,
    const float* bias_hh,
    float* rnn_0) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    sequence += instance * 16;
    initial_hidden += instance * 16;
    weight_ih += instance * 64;
    weight_hh += instance * 64;
    bias_ih += instance * 8;
    bias_hh += instance * 8;
    rnn_0 += instance * 16;

    int direction = i / 8 % 1, batch = i / 8 % 2;
    int position = i / 16;
    int steps = direction ? 1 - position : position + 1;
    int base = (direction * 2 + batch) * 8;
    float hidden[8], next[8];
    for (int j = 0; j < 8; ++j) {
        hidden[j] = initial_hidden[base + j];
    }
    for (int step = 0; step < steps; ++step) {
        int time = direction ? 0 - step : step;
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
}

__global__ void readout_1_kernel(
    const float* readout_weight,
    const float* readout_bias,
    const float* rnn_0,
    float* readout_1) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 8) return;
    readout_weight += instance * 32;
    readout_bias += instance * 4;
    rnn_0 += instance * 16;
    readout_1 += instance * 8;

    int row = i / 4, col = i % 4;
    float sum = readout_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += rnn_0[row * 8 + k] * readout_weight[col * 8 + k];
    readout_1[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* sequence = inputs[0].fp32();
    const float* initial_hidden = inputs[1].fp32();
    const float* weight_ih = inputs[2].fp32();
    const float* weight_hh = inputs[3].fp32();
    const float* bias_ih = inputs[4].fp32();
    const float* bias_hh = inputs[5].fp32();
    const float* readout_weight = inputs[6].fp32();
    const float* readout_bias = inputs[7].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 16 * instances, stream) != cudaSuccess)
        return;

    float* rnn_0 = scratch;
    rnn_0_kernel<<<instances, 32, 0, stream>>>(
        sequence, initial_hidden, weight_ih, weight_hh, bias_ih, bias_hh, rnn_0);

    float* readout_1 = output.fp32();
    readout_1_kernel<<<instances, 32, 0, stream>>>(
        readout_weight, readout_bias, rnn_0, readout_1);
    cudaFreeAsync(scratch, stream);
}
