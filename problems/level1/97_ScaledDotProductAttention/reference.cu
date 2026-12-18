#include "problem.cuh"

__global__ void output_kernel(const float* Q, const float* K, const float* V, float* out) {
    int64_t instance = blockIdx.x / 32;
    int i = (blockIdx.x % 32) * blockDim.x + threadIdx.x;
    Q += instance * 8192;
    K += instance * 8192;
    V += instance * 8192;
    out += instance * 8192;

    int head = i / 2048;
    int query = i / 32 * 32;
    float peak = -__int_as_float(0x7f800000), sum = 0, total = 0;
    for (int j = 0; j < 64; ++j) {
        int key = head * 2048 + j * 32;
        float dot = 0;
        for (int k = 0; k < 32; ++k) dot += Q[query + k] * K[key + k];
        float score = dot * rsqrtf(32.f);
        float next = fmaxf(peak, score);
        float adjust = expf(peak - next);
        float weight = expf(score - next);
        sum = sum * adjust + weight * V[key + i % 32];
        total = total * adjust + weight;
        peak = next;
    }
    out[i] = sum / total;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 8192 ||
        inputs[0].count != 8192 ||
        inputs[1].count != 8192 ||
        inputs[2].count != 8192) return;
    const float* Q = inputs[0].fp32();  // [2, 2, 64, 32]
    const float* K = inputs[1].fp32();  // [2, 2, 64, 32]
    const float* V = inputs[2].fp32();  // [2, 2, 64, 32]

    // _scaled_dot_product_efficient_attention
    float* out = output.fp32();
    output_kernel<<<32 * instances, 256, 0, stream>>>(Q, K, V, out);
}
