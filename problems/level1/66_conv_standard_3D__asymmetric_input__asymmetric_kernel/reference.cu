#include "primitives.cuh"

// Problem 1/66: 66_conv_standard_3D__asymmetric_input__asymmetric_kernel
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 80640 ||
        inputs[0].count != 55296 ||
        inputs[1].count != 2520) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 16, 24, 24]
    auto conv3d_weight = batch_view<const float>(inputs[1]);  // [8, 3, 3, 5, 7]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(80640, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv3d_weight, nullptr,
                    Window{{16, 24, 24}, {14, 20, 18}, {3, 5, 7}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 8, 1, false);
    });
}
