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

__global__ void pooled_4_kernel(const float* relu_3, float* pooled_4) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    relu_3 += instance * 4096;
    pooled_4 += instance * 1024;

    Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_4[i] = pool(i, relu_3, window, false);
}

__global__ void conv5_5_kernel(
    const float* conv5_weight,
    const float* conv5_bias,
    const float* pooled_4,
    float* conv5_5) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv5_weight += instance * 576;
    conv5_bias += instance * 8;
    pooled_4 += instance * 1024;
    conv5_5 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv5_5[i] = convolution(i, pooled_4, conv5_weight, conv5_bias, window, 8, 8, 1, false);
}

__global__ void relu_6_kernel(const float* conv5_5, float* relu_6) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv5_5 += instance * 1024;
    relu_6 += instance * 1024;

    relu_6[i] = fmaxf(conv5_5[i], 0.f);
}

__global__ void conv7_7_kernel(
    const float* conv7_weight,
    const float* conv7_bias,
    const float* relu_6,
    float* conv7_7) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv7_weight += instance * 576;
    conv7_bias += instance * 8;
    relu_6 += instance * 1024;
    conv7_7 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv7_7[i] = convolution(i, relu_6, conv7_weight, conv7_bias, window, 8, 8, 1, false);
}

__global__ void relu_8_kernel(const float* conv7_7, float* relu_8) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv7_7 += instance * 1024;
    relu_8 += instance * 1024;

    relu_8[i] = fmaxf(conv7_7[i], 0.f);
}

__global__ void pooled_9_kernel(const float* relu_8, float* pooled_9) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    relu_8 += instance * 1024;
    pooled_9 += instance * 256;

    Window window{{1, 8, 8}, {1, 4, 4}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_9[i] = pool(i, relu_8, window, false);
}

__global__ void conv10_10_kernel(
    const float* conv10_weight,
    const float* conv10_bias,
    const float* pooled_9,
    float* conv10_10) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv10_weight += instance * 576;
    conv10_bias += instance * 8;
    pooled_9 += instance * 256;
    conv10_10 += instance * 256;

    Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv10_10[i] = convolution(i, pooled_9, conv10_weight, conv10_bias, window, 8, 8, 1, false);
}

__global__ void relu_11_kernel(const float* conv10_10, float* relu_11) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv10_10 += instance * 256;
    relu_11 += instance * 256;

    relu_11[i] = fmaxf(conv10_10[i], 0.f);
}

__global__ void conv12_12_kernel(
    const float* conv12_weight,
    const float* conv12_bias,
    const float* relu_11,
    float* conv12_12) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv12_weight += instance * 576;
    conv12_bias += instance * 8;
    relu_11 += instance * 256;
    conv12_12 += instance * 256;

    Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv12_12[i] = convolution(i, relu_11, conv12_weight, conv12_bias, window, 8, 8, 1, false);
}

__global__ void relu_13_kernel(const float* conv12_12, float* relu_13) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv12_12 += instance * 256;
    relu_13 += instance * 256;

    relu_13[i] = fmaxf(conv12_12[i], 0.f);
}

__global__ void conv14_14_kernel(
    const float* conv14_weight,
    const float* conv14_bias,
    const float* relu_13,
    float* conv14_14) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv14_weight += instance * 576;
    conv14_bias += instance * 8;
    relu_13 += instance * 256;
    conv14_14 += instance * 256;

    Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv14_14[i] = convolution(i, relu_13, conv14_weight, conv14_bias, window, 8, 8, 1, false);
}

__global__ void relu_15_kernel(const float* conv14_14, float* relu_15) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv14_14 += instance * 256;
    relu_15 += instance * 256;

    relu_15[i] = fmaxf(conv14_14[i], 0.f);
}

__global__ void conv16_16_kernel(
    const float* conv16_weight,
    const float* conv16_bias,
    const float* relu_15,
    float* conv16_16) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv16_weight += instance * 576;
    conv16_bias += instance * 8;
    relu_15 += instance * 256;
    conv16_16 += instance * 256;

    Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv16_16[i] = convolution(i, relu_15, conv16_weight, conv16_bias, window, 8, 8, 1, false);
}

__global__ void relu_17_kernel(const float* conv16_16, float* relu_17) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv16_16 += instance * 256;
    relu_17 += instance * 256;

    relu_17[i] = fmaxf(conv16_16[i], 0.f);
}

__global__ void pooled_18_kernel(const float* relu_17, float* pooled_18) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    relu_17 += instance * 256;
    pooled_18 += instance * 64;

    Window window{{1, 4, 4}, {1, 2, 2}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_18[i] = pool(i, relu_17, window, false);
}

__global__ void conv19_19_kernel(
    const float* conv19_weight,
    const float* conv19_bias,
    const float* pooled_18,
    float* conv19_19) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    conv19_weight += instance * 576;
    conv19_bias += instance * 8;
    pooled_18 += instance * 64;
    conv19_19 += instance * 64;

    Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv19_19[i] = convolution(i, pooled_18, conv19_weight, conv19_bias, window, 8, 8, 1, false);
}

__global__ void relu_20_kernel(const float* conv19_19, float* relu_20) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    conv19_19 += instance * 64;
    relu_20 += instance * 64;

    relu_20[i] = fmaxf(conv19_19[i], 0.f);
}

__global__ void conv21_21_kernel(
    const float* conv21_weight,
    const float* conv21_bias,
    const float* relu_20,
    float* conv21_21) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    conv21_weight += instance * 576;
    conv21_bias += instance * 8;
    relu_20 += instance * 64;
    conv21_21 += instance * 64;

    Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv21_21[i] = convolution(i, relu_20, conv21_weight, conv21_bias, window, 8, 8, 1, false);
}

__global__ void relu_22_kernel(const float* conv21_21, float* relu_22) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    conv21_21 += instance * 64;
    relu_22 += instance * 64;

    relu_22[i] = fmaxf(conv21_21[i], 0.f);
}

__global__ void conv23_23_kernel(
    const float* conv23_weight,
    const float* conv23_bias,
    const float* relu_22,
    float* conv23_23) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    conv23_weight += instance * 576;
    conv23_bias += instance * 8;
    relu_22 += instance * 64;
    conv23_23 += instance * 64;

    Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv23_23[i] = convolution(i, relu_22, conv23_weight, conv23_bias, window, 8, 8, 1, false);
}

__global__ void relu_24_kernel(const float* conv23_23, float* relu_24) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    conv23_23 += instance * 64;
    relu_24 += instance * 64;

    relu_24[i] = fmaxf(conv23_23[i], 0.f);
}

__global__ void conv25_25_kernel(
    const float* conv25_weight,
    const float* conv25_bias,
    const float* relu_24,
    float* conv25_25) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    conv25_weight += instance * 576;
    conv25_bias += instance * 8;
    relu_24 += instance * 64;
    conv25_25 += instance * 64;

    Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv25_25[i] = convolution(i, relu_24, conv25_weight, conv25_bias, window, 8, 8, 1, false);
}

__global__ void relu_26_kernel(const float* conv25_25, float* relu_26) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    conv25_25 += instance * 64;
    relu_26 += instance * 64;

    relu_26[i] = fmaxf(conv25_25[i], 0.f);
}

__global__ void pooled_27_kernel(const float* relu_26, float* pooled_27) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    relu_26 += instance * 64;
    pooled_27 += instance * 16;

    Window window{{1, 2, 2}, {1, 1, 1}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_27[i] = pool(i, relu_26, window, false);
}

__global__ void conv28_28_kernel(
    const float* conv28_weight,
    const float* conv28_bias,
    const float* pooled_27,
    float* conv28_28) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    conv28_weight += instance * 576;
    conv28_bias += instance * 8;
    pooled_27 += instance * 16;
    conv28_28 += instance * 16;

    Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv28_28[i] = convolution(i, pooled_27, conv28_weight, conv28_bias, window, 8, 8, 1, false);
}

__global__ void relu_29_kernel(const float* conv28_28, float* relu_29) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    conv28_28 += instance * 16;
    relu_29 += instance * 16;

    relu_29[i] = fmaxf(conv28_28[i], 0.f);
}

__global__ void conv30_30_kernel(
    const float* conv30_weight,
    const float* conv30_bias,
    const float* relu_29,
    float* conv30_30) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    conv30_weight += instance * 576;
    conv30_bias += instance * 8;
    relu_29 += instance * 16;
    conv30_30 += instance * 16;

    Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv30_30[i] = convolution(i, relu_29, conv30_weight, conv30_bias, window, 8, 8, 1, false);
}

__global__ void relu_31_kernel(const float* conv30_30, float* relu_31) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    conv30_30 += instance * 16;
    relu_31 += instance * 16;

    relu_31[i] = fmaxf(conv30_30[i], 0.f);
}

__global__ void conv32_32_kernel(
    const float* conv32_weight,
    const float* conv32_bias,
    const float* relu_31,
    float* conv32_32) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    conv32_weight += instance * 576;
    conv32_bias += instance * 8;
    relu_31 += instance * 16;
    conv32_32 += instance * 16;

    Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv32_32[i] = convolution(i, relu_31, conv32_weight, conv32_bias, window, 8, 8, 1, false);
}

__global__ void relu_33_kernel(const float* conv32_32, float* relu_33) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    conv32_32 += instance * 16;
    relu_33 += instance * 16;

    relu_33[i] = fmaxf(conv32_32[i], 0.f);
}

__global__ void conv34_34_kernel(
    const float* conv34_weight,
    const float* conv34_bias,
    const float* relu_33,
    float* conv34_34) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    conv34_weight += instance * 576;
    conv34_bias += instance * 8;
    relu_33 += instance * 16;
    conv34_34 += instance * 16;

    Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv34_34[i] = convolution(i, relu_33, conv34_weight, conv34_bias, window, 8, 8, 1, false);
}

__global__ void relu_35_kernel(const float* conv34_34, float* relu_35) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    conv34_34 += instance * 16;
    relu_35 += instance * 16;

    relu_35[i] = fmaxf(conv34_34[i], 0.f);
}

__global__ void hidden_36_kernel(
    const float* hidden_weight,
    const float* hidden_bias,
    const float* relu_35,
    float* hidden_36) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    hidden_weight += instance * 128;
    hidden_bias += instance * 16;
    relu_35 += instance * 16;
    hidden_36 += instance * 32;

    int row = i / 16, col = i % 16;
    float sum = hidden_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += relu_35[row * 8 + k] * hidden_weight[col * 8 + k];
    hidden_36[i] = sum;
}

__global__ void relu_37_kernel(const float* hidden_36, float* relu_37) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    hidden_36 += instance * 32;
    relu_37 += instance * 32;

    relu_37[i] = fmaxf(hidden_36[i], 0.f);
}

__global__ void classifier_38_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* relu_37,
    float* classifier_38) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 20) return;
    classifier_weight += instance * 160;
    classifier_bias += instance * 10;
    relu_37 += instance * 32;
    classifier_38 += instance * 20;

    int row = i / 10, col = i % 10;
    float sum = classifier_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += relu_37[row * 16 + k] * classifier_weight[col * 16 + k];
    classifier_38[i] = sum;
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
    const float* conv10_weight = inputs[9].fp32();
    const float* conv10_bias = inputs[10].fp32();
    const float* conv12_weight = inputs[11].fp32();
    const float* conv12_bias = inputs[12].fp32();
    const float* conv14_weight = inputs[13].fp32();
    const float* conv14_bias = inputs[14].fp32();
    const float* conv16_weight = inputs[15].fp32();
    const float* conv16_bias = inputs[16].fp32();
    const float* conv19_weight = inputs[17].fp32();
    const float* conv19_bias = inputs[18].fp32();
    const float* conv21_weight = inputs[19].fp32();
    const float* conv21_bias = inputs[20].fp32();
    const float* conv23_weight = inputs[21].fp32();
    const float* conv23_bias = inputs[22].fp32();
    const float* conv25_weight = inputs[23].fp32();
    const float* conv25_bias = inputs[24].fp32();
    const float* conv28_weight = inputs[25].fp32();
    const float* conv28_bias = inputs[26].fp32();
    const float* conv30_weight = inputs[27].fp32();
    const float* conv30_bias = inputs[28].fp32();
    const float* conv32_weight = inputs[29].fp32();
    const float* conv32_bias = inputs[30].fp32();
    const float* conv34_weight = inputs[31].fp32();
    const float* conv34_bias = inputs[32].fp32();
    const float* hidden_weight = inputs[33].fp32();
    const float* hidden_bias = inputs[34].fp32();
    const float* classifier_weight = inputs[35].fp32();
    const float* classifier_bias = inputs[36].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 24592 * instances, stream) != cudaSuccess)
        return;

    float* conv0_0 = scratch;
    conv0_0_kernel<<<16 * instances, 256, 0, stream>>>(image, conv0_weight, conv0_bias, conv0_0);

    float* relu_1 = scratch + 4096LL * instances;
    relu_1_kernel<<<16 * instances, 256, 0, stream>>>(conv0_0, relu_1);

    float* conv2_2 = scratch + 8192LL * instances;
    conv2_2_kernel<<<16 * instances, 256, 0, stream>>>(conv2_weight, conv2_bias, relu_1, conv2_2);

    float* relu_3 = scratch + 12288LL * instances;
    relu_3_kernel<<<16 * instances, 256, 0, stream>>>(conv2_2, relu_3);

    float* pooled_4 = scratch + 16384LL * instances;
    pooled_4_kernel<<<4 * instances, 256, 0, stream>>>(relu_3, pooled_4);

    float* conv5_5 = scratch + 17408LL * instances;
    conv5_5_kernel<<<4 * instances, 256, 0, stream>>>(
        conv5_weight, conv5_bias, pooled_4, conv5_5);

    float* relu_6 = scratch + 18432LL * instances;
    relu_6_kernel<<<4 * instances, 256, 0, stream>>>(conv5_5, relu_6);

    float* conv7_7 = scratch + 19456LL * instances;
    conv7_7_kernel<<<4 * instances, 256, 0, stream>>>(conv7_weight, conv7_bias, relu_6, conv7_7);

    float* relu_8 = scratch + 20480LL * instances;
    relu_8_kernel<<<4 * instances, 256, 0, stream>>>(conv7_7, relu_8);

    float* pooled_9 = scratch + 21504LL * instances;
    pooled_9_kernel<<<instances, 256, 0, stream>>>(relu_8, pooled_9);

    float* conv10_10 = scratch + 21760LL * instances;
    conv10_10_kernel<<<instances, 256, 0, stream>>>(
        conv10_weight, conv10_bias, pooled_9, conv10_10);

    float* relu_11 = scratch + 22016LL * instances;
    relu_11_kernel<<<instances, 256, 0, stream>>>(conv10_10, relu_11);

    float* conv12_12 = scratch + 22272LL * instances;
    conv12_12_kernel<<<instances, 256, 0, stream>>>(
        conv12_weight, conv12_bias, relu_11, conv12_12);

    float* relu_13 = scratch + 22528LL * instances;
    relu_13_kernel<<<instances, 256, 0, stream>>>(conv12_12, relu_13);

    float* conv14_14 = scratch + 22784LL * instances;
    conv14_14_kernel<<<instances, 256, 0, stream>>>(
        conv14_weight, conv14_bias, relu_13, conv14_14);

    float* relu_15 = scratch + 23040LL * instances;
    relu_15_kernel<<<instances, 256, 0, stream>>>(conv14_14, relu_15);

    float* conv16_16 = scratch + 23296LL * instances;
    conv16_16_kernel<<<instances, 256, 0, stream>>>(
        conv16_weight, conv16_bias, relu_15, conv16_16);

    float* relu_17 = scratch + 23552LL * instances;
    relu_17_kernel<<<instances, 256, 0, stream>>>(conv16_16, relu_17);

    float* pooled_18 = scratch + 23808LL * instances;
    pooled_18_kernel<<<instances, 128, 0, stream>>>(relu_17, pooled_18);

    float* conv19_19 = scratch + 23872LL * instances;
    conv19_19_kernel<<<instances, 128, 0, stream>>>(
        conv19_weight, conv19_bias, pooled_18, conv19_19);

    float* relu_20 = scratch + 23936LL * instances;
    relu_20_kernel<<<instances, 128, 0, stream>>>(conv19_19, relu_20);

    float* conv21_21 = scratch + 24000LL * instances;
    conv21_21_kernel<<<instances, 128, 0, stream>>>(
        conv21_weight, conv21_bias, relu_20, conv21_21);

    float* relu_22 = scratch + 24064LL * instances;
    relu_22_kernel<<<instances, 128, 0, stream>>>(conv21_21, relu_22);

    float* conv23_23 = scratch + 24128LL * instances;
    conv23_23_kernel<<<instances, 128, 0, stream>>>(
        conv23_weight, conv23_bias, relu_22, conv23_23);

    float* relu_24 = scratch + 24192LL * instances;
    relu_24_kernel<<<instances, 128, 0, stream>>>(conv23_23, relu_24);

    float* conv25_25 = scratch + 24256LL * instances;
    conv25_25_kernel<<<instances, 128, 0, stream>>>(
        conv25_weight, conv25_bias, relu_24, conv25_25);

    float* relu_26 = scratch + 24320LL * instances;
    relu_26_kernel<<<instances, 128, 0, stream>>>(conv25_25, relu_26);

    float* pooled_27 = scratch + 24384LL * instances;
    pooled_27_kernel<<<instances, 32, 0, stream>>>(relu_26, pooled_27);

    float* conv28_28 = scratch + 24400LL * instances;
    conv28_28_kernel<<<instances, 32, 0, stream>>>(
        conv28_weight, conv28_bias, pooled_27, conv28_28);

    float* relu_29 = scratch + 24416LL * instances;
    relu_29_kernel<<<instances, 32, 0, stream>>>(conv28_28, relu_29);

    float* conv30_30 = scratch + 24432LL * instances;
    conv30_30_kernel<<<instances, 32, 0, stream>>>(
        conv30_weight, conv30_bias, relu_29, conv30_30);

    float* relu_31 = scratch + 24448LL * instances;
    relu_31_kernel<<<instances, 32, 0, stream>>>(conv30_30, relu_31);

    float* conv32_32 = scratch + 24464LL * instances;
    conv32_32_kernel<<<instances, 32, 0, stream>>>(
        conv32_weight, conv32_bias, relu_31, conv32_32);

    float* relu_33 = scratch + 24480LL * instances;
    relu_33_kernel<<<instances, 32, 0, stream>>>(conv32_32, relu_33);

    float* conv34_34 = scratch + 24496LL * instances;
    conv34_34_kernel<<<instances, 32, 0, stream>>>(
        conv34_weight, conv34_bias, relu_33, conv34_34);

    float* relu_35 = scratch + 24512LL * instances;
    relu_35_kernel<<<instances, 32, 0, stream>>>(conv34_34, relu_35);

    float* hidden_36 = scratch + 24528LL * instances;
    hidden_36_kernel<<<instances, 32, 0, stream>>>(
        hidden_weight, hidden_bias, relu_35, hidden_36);

    float* relu_37 = scratch + 24560LL * instances;
    relu_37_kernel<<<instances, 32, 0, stream>>>(hidden_36, relu_37);

    float* classifier_38 = output.fp32();
    classifier_38_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, relu_37, classifier_38);
    cudaFreeAsync(scratch, stream);
}
