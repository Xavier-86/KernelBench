#include "problem.cuh"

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

__device__ float convolution(int i, const float* x, const float* weights, const float* bias,
                             Window window, int channels, int filters, int groups, bool transpose) {
    int plane = i / window.output.size();
    int batch = plane / filters;
    int filter = plane % filters;
    int first = filter / (filters / groups) * (channels / groups);
    float sum = bias ? bias[filter] : 0;
    for (int tap = 0; tap < window.kernel.size(); ++tap) {
        int pos = window.sample(i % window.output.size(), tap, transpose);
        if (pos < 0) continue;
        for (int c = 0; c < channels / groups; ++c) {
            int pair = transpose ? (first + c) * (filters / groups) + filter % (filters / groups)
                                 : filter * (channels / groups) + c;
            int offset = (batch * channels + first + c) * window.input.size();
            sum += x[offset + pos] * weights[pair * window.kernel.size() + tap];
        }
    }
    return sum;
}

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

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void conv0_0_kernel(
    const float* image,
    const float* conv0_weight,
    const float* conv0_bias,
    float* conv0_0) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    image += instance * 1536;
    conv0_weight += instance * 216;
    conv0_bias += instance * 8;
    conv0_0 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv0_0[i] = convolution(i, image, conv0_weight, conv0_bias, window, 3, 8, 1, false);
}

__global__ void relu_1_kernel(const float* conv0_0, float* relu_1) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv0_0 += instance * 4096;
    relu_1 += instance * 4096;

    relu_1[i] = fmaxf(conv0_0[i], 0.f);
}

__global__ void conv2_2_kernel(
    const float* conv2_weight,
    const float* conv2_bias,
    const float* relu_1,
    float* conv2_2) {
    int64_t instance = blockIdx.x / 32;
    int i = (blockIdx.x % 32) * blockDim.x + threadIdx.x;
    conv2_weight += instance * 128;
    conv2_bias += instance * 16;
    relu_1 += instance * 4096;
    conv2_2 += instance * 8192;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 16, 1, false);
}

__global__ void silu_3_kernel(const float* conv2_2, float* silu_3) {
    int64_t instance = blockIdx.x / 32;
    int i = (blockIdx.x % 32) * blockDim.x + threadIdx.x;
    conv2_2 += instance * 8192;
    silu_3 += instance * 8192;

    silu_3[i] = conv2_2[i] * sigmoid(conv2_2[i]);
}

__global__ void conv4_4_kernel(
    const float* conv4_weight,
    const float* conv4_bias,
    const float* silu_3,
    float* conv4_4) {
    int64_t instance = blockIdx.x / 32;
    int i = (blockIdx.x % 32) * blockDim.x + threadIdx.x;
    conv4_weight += instance * 144;
    conv4_bias += instance * 16;
    silu_3 += instance * 8192;
    conv4_4 += instance * 8192;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv4_4[i] = convolution(i, silu_3, conv4_weight, conv4_bias, window, 16, 16, 16, false);
}

__global__ void silu_5_kernel(const float* conv4_4, float* silu_5) {
    int64_t instance = blockIdx.x / 32;
    int i = (blockIdx.x % 32) * blockDim.x + threadIdx.x;
    conv4_4 += instance * 8192;
    silu_5 += instance * 8192;

    silu_5[i] = conv4_4[i] * sigmoid(conv4_4[i]);
}

__global__ void pooled_6_kernel(const float* silu_5, float* pooled_6) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    silu_5 += instance * 8192;
    pooled_6 += instance * 32;

    Window window{{1, 16, 16}, {1, 1, 1}, {1, 16, 16},
                  {1, 16, 16}, {0, 0, 0}, {1, 1, 1}};
    pooled_6[i] = pool(i, silu_5, window, true);
}

__global__ void shrink7_7_kernel(
    const float* shrink7_weight,
    const float* shrink7_bias,
    const float* pooled_6,
    float* shrink7_7) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 8) return;
    shrink7_weight += instance * 64;
    shrink7_bias += instance * 4;
    pooled_6 += instance * 32;
    shrink7_7 += instance * 8;

    int row = i / 4, col = i % 4;
    float sum = shrink7_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += pooled_6[row * 16 + k] * shrink7_weight[col * 16 + k];
    shrink7_7[i] = sum;
}

__global__ void silu_8_kernel(const float* shrink7_7, float* silu_8) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 8) return;
    shrink7_7 += instance * 8;
    silu_8 += instance * 8;

    silu_8[i] = shrink7_7[i] * sigmoid(shrink7_7[i]);
}

__global__ void expand9_9_kernel(
    const float* expand9_weight,
    const float* expand9_bias,
    const float* silu_8,
    float* expand9_9) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    expand9_weight += instance * 64;
    expand9_bias += instance * 16;
    silu_8 += instance * 8;
    expand9_9 += instance * 32;

    int row = i / 16, col = i % 16;
    float sum = expand9_bias[col];
    for (int k = 0; k < 4; ++k)
        sum += silu_8[row * 4 + k] * expand9_weight[col * 4 + k];
    expand9_9[i] = sum;
}

__global__ void gated_10_kernel(const float* silu_5, const float* expand9_9, float* gated_10) {
    int64_t instance = blockIdx.x / 32;
    int i = (blockIdx.x % 32) * blockDim.x + threadIdx.x;
    silu_5 += instance * 8192;
    expand9_9 += instance * 32;
    gated_10 += instance * 8192;

    gated_10[i] = silu_5[i] * sigmoid(expand9_9[i / 256]);
}

__global__ void conv11_11_kernel(
    const float* conv11_weight,
    const float* conv11_bias,
    const float* gated_10,
    float* conv11_11) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv11_weight += instance * 128;
    conv11_bias += instance * 8;
    gated_10 += instance * 8192;
    conv11_11 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv11_11[i] = convolution(i, gated_10, conv11_weight, conv11_bias, window, 16, 8, 1, false);
}

__global__ void residual_12_kernel(const float* relu_1, const float* conv11_11, float* residual_12) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    relu_1 += instance * 4096;
    conv11_11 += instance * 4096;
    residual_12 += instance * 4096;

    residual_12[i] = relu_1[i] + conv11_11[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* image = inputs[0].fp32();
    const float* conv0_weight = inputs[1].fp32();
    const float* conv0_bias = inputs[2].fp32();
    const float* conv2_weight = inputs[3].fp32();
    const float* conv2_bias = inputs[4].fp32();
    const float* conv4_weight = inputs[5].fp32();
    const float* conv4_bias = inputs[6].fp32();
    const float* shrink7_weight = inputs[7].fp32();
    const float* shrink7_bias = inputs[8].fp32();
    const float* expand9_weight = inputs[9].fp32();
    const float* expand9_bias = inputs[10].fp32();
    const float* conv11_weight = inputs[11].fp32();
    const float* conv11_bias = inputs[12].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 53328 * instances, stream) != cudaSuccess)
        return;

    float* conv0_0 = scratch;
    conv0_0_kernel<<<16 * instances, 256, 0, stream>>>(image, conv0_weight, conv0_bias, conv0_0);

    float* relu_1 = scratch + 4096LL * instances;
    relu_1_kernel<<<16 * instances, 256, 0, stream>>>(conv0_0, relu_1);

    float* conv2_2 = scratch + 8192LL * instances;
    conv2_2_kernel<<<32 * instances, 256, 0, stream>>>(conv2_weight, conv2_bias, relu_1, conv2_2);

    float* silu_3 = scratch + 16384LL * instances;
    silu_3_kernel<<<32 * instances, 256, 0, stream>>>(conv2_2, silu_3);

    float* conv4_4 = scratch + 24576LL * instances;
    conv4_4_kernel<<<32 * instances, 256, 0, stream>>>(conv4_weight, conv4_bias, silu_3, conv4_4);

    float* silu_5 = scratch + 32768LL * instances;
    silu_5_kernel<<<32 * instances, 256, 0, stream>>>(conv4_4, silu_5);

    float* pooled_6 = scratch + 40960LL * instances;
    pooled_6_kernel<<<instances, 32, 0, stream>>>(silu_5, pooled_6);

    float* shrink7_7 = scratch + 40992LL * instances;
    shrink7_7_kernel<<<instances, 32, 0, stream>>>(
        shrink7_weight, shrink7_bias, pooled_6, shrink7_7);

    float* silu_8 = scratch + 41000LL * instances;
    silu_8_kernel<<<instances, 32, 0, stream>>>(shrink7_7, silu_8);

    float* expand9_9 = scratch + 41008LL * instances;
    expand9_9_kernel<<<instances, 32, 0, stream>>>(
        expand9_weight, expand9_bias, silu_8, expand9_9);

    float* gated_10 = scratch + 41040LL * instances;
    gated_10_kernel<<<32 * instances, 256, 0, stream>>>(silu_5, expand9_9, gated_10);

    float* conv11_11 = scratch + 49232LL * instances;
    conv11_11_kernel<<<16 * instances, 256, 0, stream>>>(
        conv11_weight, conv11_bias, gated_10, conv11_11);

    float* residual_12 = output.fp32();
    residual_12_kernel<<<16 * instances, 256, 0, stream>>>(relu_1, conv11_11, residual_12);
    cudaFreeAsync(scratch, stream);
}
