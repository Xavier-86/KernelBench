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
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv2_weight += instance * 32;
    conv2_bias += instance * 4;
    relu_1 += instance * 4096;
    conv2_2 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 4, 1, false);
}

__global__ void relu_3_kernel(const float* conv2_2, float* relu_3) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv2_2 += instance * 2048;
    relu_3 += instance * 2048;

    relu_3[i] = fmaxf(conv2_2[i], 0.f);
}

__global__ void conv4_4_kernel(
    const float* conv4_weight,
    const float* conv4_bias,
    const float* relu_1,
    float* conv4_4) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv4_weight += instance * 32;
    conv4_bias += instance * 4;
    relu_1 += instance * 4096;
    conv4_4 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv4_4[i] = convolution(i, relu_1, conv4_weight, conv4_bias, window, 8, 4, 1, false);
}

__global__ void relu_5_kernel(const float* conv4_4, float* relu_5) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv4_4 += instance * 2048;
    relu_5 += instance * 2048;

    relu_5[i] = fmaxf(conv4_4[i], 0.f);
}

__global__ void conv6_6_kernel(
    const float* conv6_weight,
    const float* conv6_bias,
    const float* relu_5,
    float* conv6_6) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv6_weight += instance * 144;
    conv6_bias += instance * 4;
    relu_5 += instance * 2048;
    conv6_6 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 4, 4, 1, false);
}

__global__ void relu_7_kernel(const float* conv6_6, float* relu_7) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv6_6 += instance * 2048;
    relu_7 += instance * 2048;

    relu_7[i] = fmaxf(conv6_6[i], 0.f);
}

__global__ void conv8_8_kernel(
    const float* conv8_weight,
    const float* conv8_bias,
    const float* relu_1,
    float* conv8_8) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv8_weight += instance * 32;
    conv8_bias += instance * 4;
    relu_1 += instance * 4096;
    conv8_8 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv8_8[i] = convolution(i, relu_1, conv8_weight, conv8_bias, window, 8, 4, 1, false);
}

__global__ void relu_9_kernel(const float* conv8_8, float* relu_9) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv8_8 += instance * 2048;
    relu_9 += instance * 2048;

    relu_9[i] = fmaxf(conv8_8[i], 0.f);
}

__global__ void conv10_10_kernel(
    const float* conv10_weight,
    const float* conv10_bias,
    const float* relu_9,
    float* conv10_10) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv10_weight += instance * 400;
    conv10_bias += instance * 4;
    relu_9 += instance * 2048;
    conv10_10 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 5, 5},
                  {1, 1, 1}, {0, 2, 2}, {1, 1, 1}};
    conv10_10[i] = convolution(i, relu_9, conv10_weight, conv10_bias, window, 4, 4, 1, false);
}

__global__ void relu_11_kernel(const float* conv10_10, float* relu_11) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv10_10 += instance * 2048;
    relu_11 += instance * 2048;

    relu_11[i] = fmaxf(conv10_10[i], 0.f);
}

__global__ void pool_branch_12_kernel(const float* relu_1, float* pool_branch_12) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    relu_1 += instance * 4096;
    pool_branch_12 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    pool_branch_12[i] = pool(i, relu_1, window, false);
}

__global__ void concat_13_kernel(const float* relu_3, const float* relu_7, float* concat_13) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    relu_3 += instance * 2048;
    relu_7 += instance * 2048;
    concat_13 += instance * 4096;

    int batch = i / 2048, offset = i % 2048;
    concat_13[i] = offset < 1024 ? relu_3[batch * 1024 + offset] : relu_7[batch * 1024 + offset - 1024];
}

__global__ void conv14_14_kernel(
    const float* conv14_weight,
    const float* conv14_bias,
    const float* pool_branch_12,
    float* conv14_14) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv14_weight += instance * 32;
    conv14_bias += instance * 4;
    pool_branch_12 += instance * 4096;
    conv14_14 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv14_14[i] = convolution(i, pool_branch_12, conv14_weight, conv14_bias, window, 8, 4, 1, false);
}

__global__ void relu_15_kernel(const float* conv14_14, float* relu_15) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv14_14 += instance * 2048;
    relu_15 += instance * 2048;

    relu_15[i] = fmaxf(conv14_14[i], 0.f);
}

__global__ void concat_16_kernel(const float* relu_11, const float* relu_15, float* concat_16) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    relu_11 += instance * 2048;
    relu_15 += instance * 2048;
    concat_16 += instance * 4096;

    int batch = i / 2048, offset = i % 2048;
    concat_16[i] = offset < 1024 ? relu_11[batch * 1024 + offset] : relu_15[batch * 1024 + offset - 1024];
}

__global__ void concat_17_kernel(const float* concat_13, const float* concat_16, float* concat_17) {
    int64_t instance = blockIdx.x / 32;
    int i = (blockIdx.x % 32) * blockDim.x + threadIdx.x;
    concat_13 += instance * 4096;
    concat_16 += instance * 4096;
    concat_17 += instance * 8192;

    int batch = i / 4096, offset = i % 4096;
    concat_17[i] = offset < 2048 ? concat_13[batch * 2048 + offset] : concat_16[batch * 2048 + offset - 2048];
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
    const float* conv6_weight = inputs[7].fp32();
    const float* conv6_bias = inputs[8].fp32();
    const float* conv8_weight = inputs[9].fp32();
    const float* conv8_bias = inputs[10].fp32();
    const float* conv10_weight = inputs[11].fp32();
    const float* conv10_bias = inputs[12].fp32();
    const float* conv14_weight = inputs[13].fp32();
    const float* conv14_bias = inputs[14].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 45056 * instances, stream) != cudaSuccess)
        return;

    float* conv0_0 = scratch;
    conv0_0_kernel<<<16 * instances, 256, 0, stream>>>(image, conv0_weight, conv0_bias, conv0_0);

    float* relu_1 = scratch + 4096LL * instances;
    relu_1_kernel<<<16 * instances, 256, 0, stream>>>(conv0_0, relu_1);

    float* conv2_2 = scratch + 8192LL * instances;
    conv2_2_kernel<<<8 * instances, 256, 0, stream>>>(conv2_weight, conv2_bias, relu_1, conv2_2);

    float* relu_3 = scratch + 10240LL * instances;
    relu_3_kernel<<<8 * instances, 256, 0, stream>>>(conv2_2, relu_3);

    float* conv4_4 = scratch + 12288LL * instances;
    conv4_4_kernel<<<8 * instances, 256, 0, stream>>>(conv4_weight, conv4_bias, relu_1, conv4_4);

    float* relu_5 = scratch + 14336LL * instances;
    relu_5_kernel<<<8 * instances, 256, 0, stream>>>(conv4_4, relu_5);

    float* conv6_6 = scratch + 16384LL * instances;
    conv6_6_kernel<<<8 * instances, 256, 0, stream>>>(conv6_weight, conv6_bias, relu_5, conv6_6);

    float* relu_7 = scratch + 18432LL * instances;
    relu_7_kernel<<<8 * instances, 256, 0, stream>>>(conv6_6, relu_7);

    float* conv8_8 = scratch + 20480LL * instances;
    conv8_8_kernel<<<8 * instances, 256, 0, stream>>>(conv8_weight, conv8_bias, relu_1, conv8_8);

    float* relu_9 = scratch + 22528LL * instances;
    relu_9_kernel<<<8 * instances, 256, 0, stream>>>(conv8_8, relu_9);

    float* conv10_10 = scratch + 24576LL * instances;
    conv10_10_kernel<<<8 * instances, 256, 0, stream>>>(
        conv10_weight, conv10_bias, relu_9, conv10_10);

    float* relu_11 = scratch + 26624LL * instances;
    relu_11_kernel<<<8 * instances, 256, 0, stream>>>(conv10_10, relu_11);

    float* pool_branch_12 = scratch + 28672LL * instances;
    pool_branch_12_kernel<<<16 * instances, 256, 0, stream>>>(relu_1, pool_branch_12);

    float* concat_13 = scratch + 32768LL * instances;
    concat_13_kernel<<<16 * instances, 256, 0, stream>>>(relu_3, relu_7, concat_13);

    float* conv14_14 = scratch + 36864LL * instances;
    conv14_14_kernel<<<8 * instances, 256, 0, stream>>>(
        conv14_weight, conv14_bias, pool_branch_12, conv14_14);

    float* relu_15 = scratch + 38912LL * instances;
    relu_15_kernel<<<8 * instances, 256, 0, stream>>>(conv14_14, relu_15);

    float* concat_16 = scratch + 40960LL * instances;
    concat_16_kernel<<<16 * instances, 256, 0, stream>>>(relu_11, relu_15, concat_16);

    float* concat_17 = output.fp32();
    concat_17_kernel<<<32 * instances, 256, 0, stream>>>(concat_13, concat_16, concat_17);
    cudaFreeAsync(scratch, stream);
}
