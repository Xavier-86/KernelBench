#include "problem.cuh"

__device__ double reduce_max(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] > x[best * stride]) best = j;
    }
    return x[best * stride];
}

struct Volume {
    int depth, height, width;
    __device__ int size() const { return depth * height * width; }
    __device__ int index(int z, int y, int x) const {
        return (z * height + y) * width + x;
    }
};

struct Window {
    Volume input, output, kernel, stride, padding, dilation;

    __device__ int coordinate(int out, int tap, int step, int pad, int gap, bool transpose) const {
        if (!transpose) return out * step - pad + tap * gap;
        int pos = out + pad - tap * gap;
        return pos % step == 0 ? pos / step : -1;
    }

    __device__ int sample(int i, int tap, bool transpose) const {
        int x = coordinate(i % output.width, tap % kernel.width,
                           stride.width, padding.width, dilation.width, transpose);
        int y = coordinate(i / output.width % output.height, tap / kernel.width % kernel.height,
                           stride.height, padding.height, dilation.height, transpose);
        int z = coordinate(i / (output.width * output.height), tap / (kernel.width * kernel.height),
                           stride.depth, padding.depth, dilation.depth, transpose);
        if (x < 0 || x >= input.width || y < 0 || y >= input.height || z < 0 || z >= input.depth)
            return -1;
        return input.index(z, y, x);
    }
};

__device__ float pool(int i, const float* x, Window window, bool average) {
    int base = i / window.output.size() * window.input.size();
    float value = average ? 0 : -__int_as_float(0x7f800000);
    for (int tap = 0; tap < window.kernel.size(); ++tap) {
        int pos = window.sample(i % window.output.size(), tap, false);
        if (pos >= 0)
            value = average ? value + x[base + pos] : fmaxf(value, x[base + pos]);
    }
    return average ? value / window.kernel.size() : value;
}

__device__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678f)); }

__global__ void linear_kernel(
    const float* x,
    const float* matmul_weight,
    const float* matmul_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    x += instance * 256;
    matmul_weight += instance * 131072;
    matmul_bias += instance * 1024;
    linear_out += instance * 2048;

    int row = i / 1024 % 2, col = i % 1024;
    int batch = i / 2048;
    float sum = matmul_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * matmul_weight[batch * 131072 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void avg_pool2d_kernel(const float* linear_out, float* avg_pool2d_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    linear_out += instance * 2048;
    avg_pool2d_out += instance * 128;

    avg_pool2d_out[i] = pool(i, linear_out, Window{{1, 1, 1024}, {1, 1, 64}, {1, 1, 16}, {1, 1, 16}, {0, 0, 0}, {1, 1, 1}}, true);
}

__global__ void gelu_kernel(const float* avg_pool2d_out, float* gelu_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    avg_pool2d_out += instance * 128;
    gelu_out += instance * 128;

    gelu_out[i] = gelu(avg_pool2d_out[i]);
}

__global__ void mul_kernel(const float* gelu_out, float* mul_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    gelu_out += instance * 128;
    mul_out += instance * 128;

    mul_out[i] = gelu_out[i] * 2.0f;
}

__global__ void output_kernel(const float* mul_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    mul_out += instance * 128;
    out += instance * 2;

    out[i] = reduce_max(mul_out + i / 1 * 64 + i % 1, 64, 1);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* matmul_weight = inputs[1].fp32();  // [1024, 128]
    const float* matmul_bias = inputs[2].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 2432 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, matmul_weight, matmul_bias, linear_out);

    // avg_pool2d
    float* avg_pool2d_out = scratch + 2048LL * instances;
    avg_pool2d_kernel<<<instances, 128, 0, stream>>>(linear_out, avg_pool2d_out);

    // gelu
    float* gelu_out = scratch + 2176LL * instances;
    gelu_kernel<<<instances, 128, 0, stream>>>(avg_pool2d_out, gelu_out);

    // mul
    float* mul_out = scratch + 2304LL * instances;
    mul_kernel<<<instances, 128, 0, stream>>>(gelu_out, mul_out);

    // max
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(mul_out, out);
    cudaFreeAsync(scratch, stream);
}
