#include "row_softmax.cuh"
#include "primitives.cuh"

// Problem 2/99: 99_Matmul_GELU_Softmax
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto linear_weight = batch_view<const float>(inputs[1]);  // [1024, 128]
    auto linear_bias = batch_view<const float>(inputs[2]);  // [1024]
    BatchScratch scratch(4096, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = linear_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * linear_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // gelu
    auto gelu_out = scratch.view(2048);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(linear_out[i]);
    });

    // _softmax
    auto out = batch_view<float>(output);
    row_softmax<false><<<batch.grid(2), 256, 0, stream>>>(gelu_out, out, 1024);
}
