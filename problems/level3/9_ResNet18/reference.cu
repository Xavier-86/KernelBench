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
    conv2_weight += instance * 576;
    conv2_bias += instance * 8;
    relu_1 += instance * 4096;
    conv2_2 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 8, 1, false);
}

__global__ void relu_3_kernel(const float* conv2_2, float* relu_3) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv2_2 += instance * 4096;
    relu_3 += instance * 4096;

    relu_3[i] = fmaxf(conv2_2[i], 0.f);
}

__global__ void conv4_4_kernel(
    const float* conv4_weight,
    const float* conv4_bias,
    const float* relu_3,
    float* conv4_4) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv4_weight += instance * 576;
    conv4_bias += instance * 8;
    relu_3 += instance * 4096;
    conv4_4 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 8, 8, 1, false);
}

__global__ void residual_5_kernel(const float* relu_1, const float* conv4_4, float* residual_5) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    relu_1 += instance * 4096;
    conv4_4 += instance * 4096;
    residual_5 += instance * 4096;

    residual_5[i] = relu_1[i] + conv4_4[i];
}

__global__ void relu_6_kernel(const float* residual_5, float* relu_6) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    residual_5 += instance * 4096;
    relu_6 += instance * 4096;

    relu_6[i] = fmaxf(residual_5[i], 0.f);
}

__global__ void conv7_7_kernel(
    const float* conv7_weight,
    const float* conv7_bias,
    const float* relu_6,
    float* conv7_7) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv7_weight += instance * 576;
    conv7_bias += instance * 8;
    relu_6 += instance * 4096;
    conv7_7 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv7_7[i] = convolution(i, relu_6, conv7_weight, conv7_bias, window, 8, 8, 1, false);
}

__global__ void relu_8_kernel(const float* conv7_7, float* relu_8) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv7_7 += instance * 4096;
    relu_8 += instance * 4096;

    relu_8[i] = fmaxf(conv7_7[i], 0.f);
}

__global__ void conv9_9_kernel(
    const float* conv9_weight,
    const float* conv9_bias,
    const float* relu_8,
    float* conv9_9) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv9_weight += instance * 576;
    conv9_bias += instance * 8;
    relu_8 += instance * 4096;
    conv9_9 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv9_9[i] = convolution(i, relu_8, conv9_weight, conv9_bias, window, 8, 8, 1, false);
}

__global__ void residual_10_kernel(const float* relu_6, const float* conv9_9, float* residual_10) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    relu_6 += instance * 4096;
    conv9_9 += instance * 4096;
    residual_10 += instance * 4096;

    residual_10[i] = relu_6[i] + conv9_9[i];
}

__global__ void relu_11_kernel(const float* residual_10, float* relu_11) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    residual_10 += instance * 4096;
    relu_11 += instance * 4096;

    relu_11[i] = fmaxf(residual_10[i], 0.f);
}

__global__ void pooled_12_kernel(const float* relu_11, float* pooled_12) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    relu_11 += instance * 4096;
    pooled_12 += instance * 1024;

    Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_12[i] = pool(i, relu_11, window, false);
}

__global__ void conv13_13_kernel(
    const float* conv13_weight,
    const float* conv13_bias,
    const float* pooled_12,
    float* conv13_13) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv13_weight += instance * 576;
    conv13_bias += instance * 8;
    pooled_12 += instance * 1024;
    conv13_13 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv13_13[i] = convolution(i, pooled_12, conv13_weight, conv13_bias, window, 8, 8, 1, false);
}

__global__ void relu_14_kernel(const float* conv13_13, float* relu_14) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv13_13 += instance * 1024;
    relu_14 += instance * 1024;

    relu_14[i] = fmaxf(conv13_13[i], 0.f);
}

__global__ void conv15_15_kernel(
    const float* conv15_weight,
    const float* conv15_bias,
    const float* relu_14,
    float* conv15_15) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv15_weight += instance * 576;
    conv15_bias += instance * 8;
    relu_14 += instance * 1024;
    conv15_15 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv15_15[i] = convolution(i, relu_14, conv15_weight, conv15_bias, window, 8, 8, 1, false);
}

__global__ void residual_16_kernel(const float* pooled_12, const float* conv15_15, float* residual_16) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    pooled_12 += instance * 1024;
    conv15_15 += instance * 1024;
    residual_16 += instance * 1024;

    residual_16[i] = pooled_12[i] + conv15_15[i];
}

__global__ void relu_17_kernel(const float* residual_16, float* relu_17) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_16 += instance * 1024;
    relu_17 += instance * 1024;

    relu_17[i] = fmaxf(residual_16[i], 0.f);
}

__global__ void conv18_18_kernel(
    const float* conv18_weight,
    const float* conv18_bias,
    const float* relu_17,
    float* conv18_18) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv18_weight += instance * 576;
    conv18_bias += instance * 8;
    relu_17 += instance * 1024;
    conv18_18 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv18_18[i] = convolution(i, relu_17, conv18_weight, conv18_bias, window, 8, 8, 1, false);
}

__global__ void relu_19_kernel(const float* conv18_18, float* relu_19) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv18_18 += instance * 1024;
    relu_19 += instance * 1024;

    relu_19[i] = fmaxf(conv18_18[i], 0.f);
}

__global__ void conv20_20_kernel(
    const float* conv20_weight,
    const float* conv20_bias,
    const float* relu_19,
    float* conv20_20) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv20_weight += instance * 576;
    conv20_bias += instance * 8;
    relu_19 += instance * 1024;
    conv20_20 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv20_20[i] = convolution(i, relu_19, conv20_weight, conv20_bias, window, 8, 8, 1, false);
}

__global__ void residual_21_kernel(const float* relu_17, const float* conv20_20, float* residual_21) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    relu_17 += instance * 1024;
    conv20_20 += instance * 1024;
    residual_21 += instance * 1024;

    residual_21[i] = relu_17[i] + conv20_20[i];
}

__global__ void relu_22_kernel(const float* residual_21, float* relu_22) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_21 += instance * 1024;
    relu_22 += instance * 1024;

    relu_22[i] = fmaxf(residual_21[i], 0.f);
}

__global__ void pooled_23_kernel(const float* relu_22, float* pooled_23) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    relu_22 += instance * 1024;
    pooled_23 += instance * 16;

    Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                  {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
    pooled_23[i] = pool(i, relu_22, window, true);
}

__global__ void classifier_24_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* pooled_23,
    float* classifier_24) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 20) return;
    classifier_weight += instance * 80;
    classifier_bias += instance * 10;
    pooled_23 += instance * 16;
    classifier_24 += instance * 20;

    int row = i / 10, col = i % 10;
    float sum = classifier_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += pooled_23[row * 8 + k] * classifier_weight[col * 8 + k];
    classifier_24[i] = sum;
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
    const float* conv7_weight = inputs[7].fp32();
    const float* conv7_bias = inputs[8].fp32();
    const float* conv9_weight = inputs[9].fp32();
    const float* conv9_bias = inputs[10].fp32();
    const float* conv13_weight = inputs[11].fp32();
    const float* conv13_bias = inputs[12].fp32();
    const float* conv15_weight = inputs[13].fp32();
    const float* conv15_bias = inputs[14].fp32();
    const float* conv18_weight = inputs[15].fp32();
    const float* conv18_bias = inputs[16].fp32();
    const float* conv20_weight = inputs[17].fp32();
    const float* conv20_bias = inputs[18].fp32();
    const float* classifier_weight = inputs[19].fp32();
    const float* classifier_bias = inputs[20].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 60432 * instances, stream) != cudaSuccess)
        return;

    float* conv0_0 = scratch;
    conv0_0_kernel<<<16 * instances, 256, 0, stream>>>(image, conv0_weight, conv0_bias, conv0_0);

    float* relu_1 = scratch + 4096LL * instances;
    relu_1_kernel<<<16 * instances, 256, 0, stream>>>(conv0_0, relu_1);

    float* conv2_2 = scratch + 8192LL * instances;
    conv2_2_kernel<<<16 * instances, 256, 0, stream>>>(conv2_weight, conv2_bias, relu_1, conv2_2);

    float* relu_3 = scratch + 12288LL * instances;
    relu_3_kernel<<<16 * instances, 256, 0, stream>>>(conv2_2, relu_3);

    float* conv4_4 = scratch + 16384LL * instances;
    conv4_4_kernel<<<16 * instances, 256, 0, stream>>>(conv4_weight, conv4_bias, relu_3, conv4_4);

    float* residual_5 = scratch + 20480LL * instances;
    residual_5_kernel<<<16 * instances, 256, 0, stream>>>(relu_1, conv4_4, residual_5);

    float* relu_6 = scratch + 24576LL * instances;
    relu_6_kernel<<<16 * instances, 256, 0, stream>>>(residual_5, relu_6);

    float* conv7_7 = scratch + 28672LL * instances;
    conv7_7_kernel<<<16 * instances, 256, 0, stream>>>(conv7_weight, conv7_bias, relu_6, conv7_7);

    float* relu_8 = scratch + 32768LL * instances;
    relu_8_kernel<<<16 * instances, 256, 0, stream>>>(conv7_7, relu_8);

    float* conv9_9 = scratch + 36864LL * instances;
    conv9_9_kernel<<<16 * instances, 256, 0, stream>>>(conv9_weight, conv9_bias, relu_8, conv9_9);

    float* residual_10 = scratch + 40960LL * instances;
    residual_10_kernel<<<16 * instances, 256, 0, stream>>>(relu_6, conv9_9, residual_10);

    float* relu_11 = scratch + 45056LL * instances;
    relu_11_kernel<<<16 * instances, 256, 0, stream>>>(residual_10, relu_11);

    float* pooled_12 = scratch + 49152LL * instances;
    pooled_12_kernel<<<4 * instances, 256, 0, stream>>>(relu_11, pooled_12);

    float* conv13_13 = scratch + 50176LL * instances;
    conv13_13_kernel<<<4 * instances, 256, 0, stream>>>(
        conv13_weight, conv13_bias, pooled_12, conv13_13);

    float* relu_14 = scratch + 51200LL * instances;
    relu_14_kernel<<<4 * instances, 256, 0, stream>>>(conv13_13, relu_14);

    float* conv15_15 = scratch + 52224LL * instances;
    conv15_15_kernel<<<4 * instances, 256, 0, stream>>>(
        conv15_weight, conv15_bias, relu_14, conv15_15);

    float* residual_16 = scratch + 53248LL * instances;
    residual_16_kernel<<<4 * instances, 256, 0, stream>>>(pooled_12, conv15_15, residual_16);

    float* relu_17 = scratch + 54272LL * instances;
    relu_17_kernel<<<4 * instances, 256, 0, stream>>>(residual_16, relu_17);

    float* conv18_18 = scratch + 55296LL * instances;
    conv18_18_kernel<<<4 * instances, 256, 0, stream>>>(
        conv18_weight, conv18_bias, relu_17, conv18_18);

    float* relu_19 = scratch + 56320LL * instances;
    relu_19_kernel<<<4 * instances, 256, 0, stream>>>(conv18_18, relu_19);

    float* conv20_20 = scratch + 57344LL * instances;
    conv20_20_kernel<<<4 * instances, 256, 0, stream>>>(
        conv20_weight, conv20_bias, relu_19, conv20_20);

    float* residual_21 = scratch + 58368LL * instances;
    residual_21_kernel<<<4 * instances, 256, 0, stream>>>(relu_17, conv20_20, residual_21);

    float* relu_22 = scratch + 59392LL * instances;
    relu_22_kernel<<<4 * instances, 256, 0, stream>>>(residual_21, relu_22);

    float* pooled_23 = scratch + 60416LL * instances;
    pooled_23_kernel<<<instances, 32, 0, stream>>>(relu_22, pooled_23);

    float* classifier_24 = output.fp32();
    classifier_24_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, pooled_23, classifier_24);
    cudaFreeAsync(scratch, stream);
}
