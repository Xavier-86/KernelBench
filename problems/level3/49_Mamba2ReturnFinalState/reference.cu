#include "problem.cuh"

__global__ void scan_0_kernel(
    const float* signal,
    const float* decay,
    const float* input_map,
    float* scan_0) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    signal += instance * 256;
    decay += instance * 64;
    input_map += instance * 256;
    scan_0 += instance * 64;

    int batch = i / 32, last = 15, head = i / 16 % 2, feature = i / 4 % 4;
    float state[4] = {};
    for (int j = 0; j <= last; ++j) {
        int row = (batch * 16 + j) * 2 + head;
        for (int k = 0; k < 4; ++k)
            state[k] = expf(decay[row]) * state[k] + signal[row * 4 + feature] * input_map[row * 4 + k];
    }
    scan_0[i] = state[i % 4];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* signal = inputs[0].fp32();
    const float* decay = inputs[1].fp32();
    const float* input_map = inputs[2].fp32();

    float* scan_0 = output.fp32();
    scan_0_kernel<<<instances, 128, 0, stream>>>(signal, decay, input_map, scan_0);
}
