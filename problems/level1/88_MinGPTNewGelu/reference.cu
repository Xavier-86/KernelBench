#include "primitives.cuh"

// Problem 1/88: 88_MinGPTNewGelu
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 257]
    BatchScratch scratch(3598, batch, stream);
    if (!scratch.data) return;

    // mul
    auto mul_out = scratch.view(0);
    batch.parallel_for(514, stream, [=] __device__ (int i) {
        mul_out[i] = x[i] * 0.5f;
    });

    // pow
    auto pow_out = scratch.view(514);
    batch.parallel_for(514, stream, [=] __device__ (int i) {
        pow_out[i] = powf(x[i], 3.0f);
    });

    // mul
    auto mul_out_2 = scratch.view(1028);
    batch.parallel_for(514, stream, [=] __device__ (int i) {
        mul_out_2[i] = pow_out[i] * 0.044715f;
    });

    // add
    auto add_out = scratch.view(1542);
    batch.parallel_for(514, stream, [=] __device__ (int i) {
        add_out[i] = x[i] + mul_out_2[i];
    });

    // mul
    auto mul_out_3 = scratch.view(2056);
    batch.parallel_for(514, stream, [=] __device__ (int i) {
        mul_out_3[i] = add_out[i] * 0.7978845608028654f;
    });

    // tanh
    auto tanh_out = scratch.view(2570);
    batch.parallel_for(514, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(mul_out_3[i]);
    });

    // add
    auto add_out_2 = scratch.view(3084);
    batch.parallel_for(514, stream, [=] __device__ (int i) {
        add_out_2[i] = tanh_out[i] + 1.0f;
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(514, stream, [=] __device__ (int i) {
        out[i] = mul_out[i] * add_out_2[i];
    });
}
