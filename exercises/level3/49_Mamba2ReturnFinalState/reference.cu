#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* signal = inputs[0].fp32();
    const auto* decay = inputs[1].fp32();
    const auto* input_map = inputs[2].fp32();

    float* scan_0 = output.fp32();
    parallel_for(64, stream, [=] __device__ (int i) {
        int batch = i / 32, last = 15, head = i / 16 % 2, feature = i / 4 % 4;
        float state[4] = {};
        for (int j = 0; j <= last; ++j) {
            int row = (batch * 16 + j) * 2 + head;
            for (int k = 0; k < 4; ++k)
                state[k] = expf(decay[row]) * state[k] + signal[row * 4 + feature] * input_map[row * 4 + k];
        }
        scan_0[i] = state[i % 4];
    });
}
