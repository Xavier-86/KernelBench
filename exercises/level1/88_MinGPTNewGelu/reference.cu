#include "primitives.cuh"

// Exercise 1/88: 88_MinGPTNewGelu (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 257]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 3598 * sizeof(float), stream) != cudaSuccess) return;

    // mul
    auto* mul_out = scratch + 0;
    parallel_for(514, stream, [=] __device__ (int i) {
        mul_out[i] = x[i] * 0.5f;
    });

    // pow
    auto* pow_out = scratch + 514;
    parallel_for(514, stream, [=] __device__ (int i) {
        pow_out[i] = powf(x[i], 3.0f);
    });

    // mul
    auto* mul_out_2 = scratch + 1028;
    parallel_for(514, stream, [=] __device__ (int i) {
        mul_out_2[i] = pow_out[i] * 0.044715f;
    });

    // add
    auto* add_out = scratch + 1542;
    parallel_for(514, stream, [=] __device__ (int i) {
        add_out[i] = x[i] + mul_out_2[i];
    });

    // mul
    auto* mul_out_3 = scratch + 2056;
    parallel_for(514, stream, [=] __device__ (int i) {
        mul_out_3[i] = add_out[i] * 0.7978845608028654f;
    });

    // tanh
    auto* tanh_out = scratch + 2570;
    parallel_for(514, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(mul_out_3[i]);
    });

    // add
    auto* add_out_2 = scratch + 3084;
    parallel_for(514, stream, [=] __device__ (int i) {
        add_out_2[i] = tanh_out[i] + 1.0f;
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(514, stream, [=] __device__ (int i) {
        out[i] = mul_out[i] * add_out_2[i];
    });
    cudaFreeAsync(scratch, stream);
}
