#include "primitives.cuh"

// Problem 1/97: 97_ScaledDotProductAttention
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 8192 ||
        inputs[0].count != 8192 ||
        inputs[1].count != 8192 ||
        inputs[2].count != 8192) return;
    auto Q = batch_view<const float>(inputs[0]);  // [2, 2, 64, 32]
    auto K = batch_view<const float>(inputs[1]);  // [2, 2, 64, 32]
    auto V = batch_view<const float>(inputs[2]);  // [2, 2, 64, 32]

    // _scaled_dot_product_efficient_attention
    auto out = batch_view<float>(output);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        int head = i / 2048;
        int query = i / 32 * 32;
        float peak = -CUDART_INF_F, sum = 0, total = 0;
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
    });
}
