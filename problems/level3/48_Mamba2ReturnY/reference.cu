#include "problem.cuh"

__global__ void scan_0_kernel(
    const float* signal,
    const float* decay,
    const float* input_map,
    const float* output_map,
    float* scan_0) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    signal += instance * 256;
    decay += instance * 64;
    input_map += instance * 256;
    output_map += instance * 256;
    scan_0 += instance * 256;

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
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* signal = inputs[0].fp32();
    const float* decay = inputs[1].fp32();
    const float* input_map = inputs[2].fp32();
    const float* output_map = inputs[3].fp32();

    float* scan_0 = output.fp32();
    scan_0_kernel<<<instances, 256, 0, stream>>>(signal, decay, input_map, output_map, scan_0);
}
