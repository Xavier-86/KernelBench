#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* signal = inputs[0].fp32();
    const auto* decay = inputs[1].fp32();
    const auto* input_map = inputs[2].fp32();
    const auto* output_map = inputs[3].fp32();

    float* scan_0 = output.fp32();
    parallel_for(256, stream, [=] __device__ (int i) {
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
