#include "problem.cuh"

__global__ void output_kernel(const float* predictions, const float* targets, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 1) return;
    predictions += instance * 256;
    targets += instance * 256;
    out += instance * 1;

    float sum = 0;
    for (int j = 0; j < 256; ++j) {
        float d = fabsf(predictions[j] - targets[j]);
        sum += d < 1.f ? 0.5f * d * d : d - 0.5f;
    }
    out[i] = sum / 256;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256) return;
    const float* predictions = inputs[0].fp32();  // [2, 128]
    const float* targets = inputs[1].fp32();  // [2, 128]

    // smooth_l1_loss
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(predictions, targets, out);
}
