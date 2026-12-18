#include "problem.cuh"

__device__ double reduce_argmin(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] < x[best * stride]) best = j;
    }
    return best;
}

__global__ void output_kernel(const float* x, int64_t* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 66) return;
    x += instance * 2112;
    out += instance * 66;

    out[i] = reduce_argmin(x + i / 33 * 1056 + i % 33, 32, 33);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 66 ||
        inputs[0].count != 2112) return;
    const float* x = inputs[0].fp32();  // [2, 32, 33]

    // argmin
    int64_t* out = static_cast<int64_t*>(output.data);
    output_kernel<<<instances, 128, 0, stream>>>(x, out);
}
