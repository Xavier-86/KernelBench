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
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv2_weight += instance * 32;
    conv2_bias += instance * 8;
    relu_1 += instance * 4096;
    conv2_2 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 8, 2, false);
}

__global__ void relu_3_kernel(const float* conv2_2, float* relu_3) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv2_2 += instance * 4096;
    relu_3 += instance * 4096;

    relu_3[i] = fmaxf(conv2_2[i], 0.f);
}

__global__ void shuffled_4_kernel(const float* relu_3, float* shuffled_4) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    relu_3 += instance * 4096;
    shuffled_4 += instance * 4096;

    int channel = (i / 256) % 8;
    int source = (channel % 2) * 4 + channel / 2;
    shuffled_4[i] = relu_3[i + (source - channel) * 256];
}

__global__ void conv5_5_kernel(
    const float* conv5_weight,
    const float* conv5_bias,
    const float* shuffled_4,
    float* conv5_5) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv5_weight += instance * 72;
    conv5_bias += instance * 8;
    shuffled_4 += instance * 4096;
    conv5_5 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv5_5[i] = convolution(i, shuffled_4, conv5_weight, conv5_bias, window, 8, 8, 8, false);
}

__global__ void relu_6_kernel(const float* conv5_5, float* relu_6) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv5_5 += instance * 4096;
    relu_6 += instance * 4096;

    relu_6[i] = fmaxf(conv5_5[i], 0.f);
}

__global__ void conv7_7_kernel(
    const float* conv7_weight,
    const float* conv7_bias,
    const float* relu_6,
    float* conv7_7) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv7_weight += instance * 32;
    conv7_bias += instance * 8;
    relu_6 += instance * 4096;
    conv7_7 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv7_7[i] = convolution(i, relu_6, conv7_weight, conv7_bias, window, 8, 8, 2, false);
}

__global__ void residual_8_kernel(const float* relu_1, const float* conv7_7, float* residual_8) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    relu_1 += instance * 4096;
    conv7_7 += instance * 4096;
    residual_8 += instance * 4096;

    residual_8[i] = relu_1[i] + conv7_7[i];
}

__global__ void relu_9_kernel(const float* residual_8, float* relu_9) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    residual_8 += instance * 4096;
    relu_9 += instance * 4096;

    relu_9[i] = fmaxf(residual_8[i], 0.f);
}

__global__ void pooled_10_kernel(const float* relu_9, float* pooled_10) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    relu_9 += instance * 4096;
    pooled_10 += instance * 1024;

    Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_10[i] = pool(i, relu_9, window, false);
}

__global__ void conv11_11_kernel(
    const float* conv11_weight,
    const float* conv11_bias,
    const float* pooled_10,
    float* conv11_11) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv11_weight += instance * 32;
    conv11_bias += instance * 8;
    pooled_10 += instance * 1024;
    conv11_11 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv11_11[i] = convolution(i, pooled_10, conv11_weight, conv11_bias, window, 8, 8, 2, false);
}

__global__ void relu_12_kernel(const float* conv11_11, float* relu_12) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv11_11 += instance * 1024;
    relu_12 += instance * 1024;

    relu_12[i] = fmaxf(conv11_11[i], 0.f);
}

__global__ void shuffled_13_kernel(const float* relu_12, float* shuffled_13) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    relu_12 += instance * 1024;
    shuffled_13 += instance * 1024;

    int channel = (i / 64) % 8;
    int source = (channel % 2) * 4 + channel / 2;
    shuffled_13[i] = relu_12[i + (source - channel) * 64];
}

__global__ void conv14_14_kernel(
    const float* conv14_weight,
    const float* conv14_bias,
    const float* shuffled_13,
    float* conv14_14) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv14_weight += instance * 72;
    conv14_bias += instance * 8;
    shuffled_13 += instance * 1024;
    conv14_14 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv14_14[i] = convolution(i, shuffled_13, conv14_weight, conv14_bias, window, 8, 8, 8, false);
}

__global__ void relu_15_kernel(const float* conv14_14, float* relu_15) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv14_14 += instance * 1024;
    relu_15 += instance * 1024;

    relu_15[i] = fmaxf(conv14_14[i], 0.f);
}

__global__ void conv16_16_kernel(
    const float* conv16_weight,
    const float* conv16_bias,
    const float* relu_15,
    float* conv16_16) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv16_weight += instance * 32;
    conv16_bias += instance * 8;
    relu_15 += instance * 1024;
    conv16_16 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv16_16[i] = convolution(i, relu_15, conv16_weight, conv16_bias, window, 8, 8, 2, false);
}

__global__ void residual_17_kernel(const float* pooled_10, const float* conv16_16, float* residual_17) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    pooled_10 += instance * 1024;
    conv16_16 += instance * 1024;
    residual_17 += instance * 1024;

    residual_17[i] = pooled_10[i] + conv16_16[i];
}

__global__ void relu_18_kernel(const float* residual_17, float* relu_18) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_17 += instance * 1024;
    relu_18 += instance * 1024;

    relu_18[i] = fmaxf(residual_17[i], 0.f);
}

__global__ void pooled_19_kernel(const float* relu_18, float* pooled_19) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    relu_18 += instance * 1024;
    pooled_19 += instance * 16;

    Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                  {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
    pooled_19[i] = pool(i, relu_18, window, true);
}

__global__ void classifier_20_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* pooled_19,
    float* classifier_20) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 20) return;
    classifier_weight += instance * 80;
    classifier_bias += instance * 10;
    pooled_19 += instance * 16;
    classifier_20 += instance * 20;

    int row = i / 10, col = i % 10;
    float sum = classifier_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += pooled_19[row * 8 + k] * classifier_weight[col * 8 + k];
    classifier_20[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* image = inputs[0].fp32();
    const float* conv0_weight = inputs[1].fp32();
    const float* conv0_bias = inputs[2].fp32();
    const float* conv2_weight = inputs[3].fp32();
    const float* conv2_bias = inputs[4].fp32();
    const float* conv5_weight = inputs[5].fp32();
    const float* conv5_bias = inputs[6].fp32();
    const float* conv7_weight = inputs[7].fp32();
    const float* conv7_bias = inputs[8].fp32();
    const float* conv11_weight = inputs[9].fp32();
    const float* conv11_bias = inputs[10].fp32();
    const float* conv14_weight = inputs[11].fp32();
    const float* conv14_bias = inputs[12].fp32();
    const float* conv16_weight = inputs[13].fp32();
    const float* conv16_bias = inputs[14].fp32();
    const float* classifier_weight = inputs[15].fp32();
    const float* classifier_bias = inputs[16].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 50192 * instances, stream) != cudaSuccess)
        return;

    float* conv0_0 = scratch;
    conv0_0_kernel<<<16 * instances, 256, 0, stream>>>(image, conv0_weight, conv0_bias, conv0_0);

    float* relu_1 = scratch + 4096LL * instances;
    relu_1_kernel<<<16 * instances, 256, 0, stream>>>(conv0_0, relu_1);

    float* conv2_2 = scratch + 8192LL * instances;
    conv2_2_kernel<<<16 * instances, 256, 0, stream>>>(conv2_weight, conv2_bias, relu_1, conv2_2);

    float* relu_3 = scratch + 12288LL * instances;
    relu_3_kernel<<<16 * instances, 256, 0, stream>>>(conv2_2, relu_3);

    float* shuffled_4 = scratch + 16384LL * instances;
    shuffled_4_kernel<<<16 * instances, 256, 0, stream>>>(relu_3, shuffled_4);

    float* conv5_5 = scratch + 20480LL * instances;
    conv5_5_kernel<<<16 * instances, 256, 0, stream>>>(
        conv5_weight, conv5_bias, shuffled_4, conv5_5);

    float* relu_6 = scratch + 24576LL * instances;
    relu_6_kernel<<<16 * instances, 256, 0, stream>>>(conv5_5, relu_6);

    float* conv7_7 = scratch + 28672LL * instances;
    conv7_7_kernel<<<16 * instances, 256, 0, stream>>>(conv7_weight, conv7_bias, relu_6, conv7_7);

    float* residual_8 = scratch + 32768LL * instances;
    residual_8_kernel<<<16 * instances, 256, 0, stream>>>(relu_1, conv7_7, residual_8);

    float* relu_9 = scratch + 36864LL * instances;
    relu_9_kernel<<<16 * instances, 256, 0, stream>>>(residual_8, relu_9);

    float* pooled_10 = scratch + 40960LL * instances;
    pooled_10_kernel<<<4 * instances, 256, 0, stream>>>(relu_9, pooled_10);

    float* conv11_11 = scratch + 41984LL * instances;
    conv11_11_kernel<<<4 * instances, 256, 0, stream>>>(
        conv11_weight, conv11_bias, pooled_10, conv11_11);

    float* relu_12 = scratch + 43008LL * instances;
    relu_12_kernel<<<4 * instances, 256, 0, stream>>>(conv11_11, relu_12);

    float* shuffled_13 = scratch + 44032LL * instances;
    shuffled_13_kernel<<<4 * instances, 256, 0, stream>>>(relu_12, shuffled_13);

    float* conv14_14 = scratch + 45056LL * instances;
    conv14_14_kernel<<<4 * instances, 256, 0, stream>>>(
        conv14_weight, conv14_bias, shuffled_13, conv14_14);

    float* relu_15 = scratch + 46080LL * instances;
    relu_15_kernel<<<4 * instances, 256, 0, stream>>>(conv14_14, relu_15);

    float* conv16_16 = scratch + 47104LL * instances;
    conv16_16_kernel<<<4 * instances, 256, 0, stream>>>(
        conv16_weight, conv16_bias, relu_15, conv16_16);

    float* residual_17 = scratch + 48128LL * instances;
    residual_17_kernel<<<4 * instances, 256, 0, stream>>>(pooled_10, conv16_16, residual_17);

    float* relu_18 = scratch + 49152LL * instances;
    relu_18_kernel<<<4 * instances, 256, 0, stream>>>(residual_17, relu_18);

    float* pooled_19 = scratch + 50176LL * instances;
    pooled_19_kernel<<<instances, 32, 0, stream>>>(relu_18, pooled_19);

    float* classifier_20 = output.fp32();
    classifier_20_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, pooled_19, classifier_20);
    cudaFreeAsync(scratch, stream);
}
