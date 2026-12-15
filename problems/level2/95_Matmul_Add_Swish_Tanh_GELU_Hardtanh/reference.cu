#include "primitives.cuh"

// Problem 2/95: 95_Matmul_Add_Swish_Tanh_GELU_Hardtanh
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1024 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto add_value = batch_view<const float>(inputs[1]);  // [1024]
    auto matmul_weight = batch_view<const float>(inputs[2]);  // [1024, 128]
    auto matmul_bias = batch_view<const float>(inputs[3]);  // [1024]
    BatchScratch scratch(12288, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = matmul_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * matmul_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // add
    auto add_out = scratch.view(2048);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        add_out[i] = linear_out[i] + add_value[i / 1 % 1024];
    });

    // sigmoid
    auto sigmoid_out = scratch.view(4096);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(add_out[i]);
    });

    // mul
    auto mul_out = scratch.view(6144);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        mul_out[i] = sigmoid_out[i] * add_out[i];
    });

    // tanh
    auto tanh_out = scratch.view(8192);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(mul_out[i]);
    });

    // gelu
    auto gelu_out = scratch.view(10240);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(tanh_out[i]);
    });

    // hardtanh
    auto out = batch_view<float>(output);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = fminf(1.0f, fmaxf(-1.0f, gelu_out[i]));
    });
}
