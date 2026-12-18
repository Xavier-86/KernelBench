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

__global__ void pooled_13_kernel(const float* residual_12, float* pooled_13) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_12 += instance * 4096;
    pooled_13 += instance * 1024;

    Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_13[i] = pool(i, residual_12, window, false);
}

__global__ void conv14_14_kernel(
    const float* conv14_weight,
    const float* conv14_bias,
    const float* pooled_13,
    float* conv14_14) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv14_weight += instance * 128;
    conv14_bias += instance * 16;
    pooled_13 += instance * 1024;
    conv14_14 += instance * 2048;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv14_14[i] = convolution(i, pooled_13, conv14_weight, conv14_bias, window, 8, 16, 1, false);
}

__global__ void silu_15_kernel(const float* conv14_14, float* silu_15) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv14_14 += instance * 2048;
    silu_15 += instance * 2048;

    silu_15[i] = conv14_14[i] * sigmoid(conv14_14[i]);
}

__global__ void conv16_16_kernel(
    const float* conv16_weight,
    const float* conv16_bias,
    const float* silu_15,
    float* conv16_16) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv16_weight += instance * 144;
    conv16_bias += instance * 16;
    silu_15 += instance * 2048;
    conv16_16 += instance * 2048;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv16_16[i] = convolution(i, silu_15, conv16_weight, conv16_bias, window, 16, 16, 16, false);
}

__global__ void silu_17_kernel(const float* conv16_16, float* silu_17) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv16_16 += instance * 2048;
    silu_17 += instance * 2048;

    silu_17[i] = conv16_16[i] * sigmoid(conv16_16[i]);
}

__global__ void pooled_18_kernel(const float* silu_17, float* pooled_18) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    silu_17 += instance * 2048;
    pooled_18 += instance * 32;

    Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                  {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
    pooled_18[i] = pool(i, silu_17, window, true);
}

__global__ void shrink19_19_kernel(
    const float* shrink19_weight,
    const float* shrink19_bias,
    const float* pooled_18,
    float* shrink19_19) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 8) return;
    shrink19_weight += instance * 64;
    shrink19_bias += instance * 4;
    pooled_18 += instance * 32;
    shrink19_19 += instance * 8;

    int row = i / 4, col = i % 4;
    float sum = shrink19_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += pooled_18[row * 16 + k] * shrink19_weight[col * 16 + k];
    shrink19_19[i] = sum;
}

__global__ void silu_20_kernel(const float* shrink19_19, float* silu_20) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 8) return;
    shrink19_19 += instance * 8;
    silu_20 += instance * 8;

    silu_20[i] = shrink19_19[i] * sigmoid(shrink19_19[i]);
}

__global__ void expand21_21_kernel(
    const float* expand21_weight,
    const float* expand21_bias,
    const float* silu_20,
    float* expand21_21) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    expand21_weight += instance * 64;
    expand21_bias += instance * 16;
    silu_20 += instance * 8;
    expand21_21 += instance * 32;

    int row = i / 16, col = i % 16;
    float sum = expand21_bias[col];
    for (int k = 0; k < 4; ++k)
        sum += silu_20[row * 4 + k] * expand21_weight[col * 4 + k];
    expand21_21[i] = sum;
}

__global__ void gated_22_kernel(const float* silu_17, const float* expand21_21, float* gated_22) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    silu_17 += instance * 2048;
    expand21_21 += instance * 32;
    gated_22 += instance * 2048;

    gated_22[i] = silu_17[i] * sigmoid(expand21_21[i / 64]);
}

__global__ void conv23_23_kernel(
    const float* conv23_weight,
    const float* conv23_bias,
    const float* gated_22,
    float* conv23_23) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv23_weight += instance * 128;
    conv23_bias += instance * 8;
    gated_22 += instance * 2048;
    conv23_23 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv23_23[i] = convolution(i, gated_22, conv23_weight, conv23_bias, window, 16, 8, 1, false);
}

__global__ void residual_24_kernel(const float* pooled_13, const float* conv23_23, float* residual_24) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    pooled_13 += instance * 1024;
    conv23_23 += instance * 1024;
    residual_24 += instance * 1024;

    residual_24[i] = pooled_13[i] + conv23_23[i];
}

__global__ void conv25_25_kernel(
    const float* conv25_weight,
    const float* conv25_bias,
    const float* residual_24,
    float* conv25_25) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv25_weight += instance * 128;
    conv25_bias += instance * 16;
    residual_24 += instance * 1024;
    conv25_25 += instance * 2048;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv25_25[i] = convolution(i, residual_24, conv25_weight, conv25_bias, window, 8, 16, 1, false);
}

__global__ void silu_26_kernel(const float* conv25_25, float* silu_26) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv25_25 += instance * 2048;
    silu_26 += instance * 2048;

    silu_26[i] = conv25_25[i] * sigmoid(conv25_25[i]);
}

__global__ void conv27_27_kernel(
    const float* conv27_weight,
    const float* conv27_bias,
    const float* silu_26,
    float* conv27_27) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv27_weight += instance * 144;
    conv27_bias += instance * 16;
    silu_26 += instance * 2048;
    conv27_27 += instance * 2048;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv27_27[i] = convolution(i, silu_26, conv27_weight, conv27_bias, window, 16, 16, 16, false);
}

__global__ void silu_28_kernel(const float* conv27_27, float* silu_28) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv27_27 += instance * 2048;
    silu_28 += instance * 2048;

    silu_28[i] = conv27_27[i] * sigmoid(conv27_27[i]);
}

__global__ void pooled_29_kernel(const float* silu_28, float* pooled_29) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    silu_28 += instance * 2048;
    pooled_29 += instance * 32;

    Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                  {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
    pooled_29[i] = pool(i, silu_28, window, true);
}

__global__ void shrink30_30_kernel(
    const float* shrink30_weight,
    const float* shrink30_bias,
    const float* pooled_29,
    float* shrink30_30) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 8) return;
    shrink30_weight += instance * 64;
    shrink30_bias += instance * 4;
    pooled_29 += instance * 32;
    shrink30_30 += instance * 8;

    int row = i / 4, col = i % 4;
    float sum = shrink30_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += pooled_29[row * 16 + k] * shrink30_weight[col * 16 + k];
    shrink30_30[i] = sum;
}

__global__ void silu_31_kernel(const float* shrink30_30, float* silu_31) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 8) return;
    shrink30_30 += instance * 8;
    silu_31 += instance * 8;

    silu_31[i] = shrink30_30[i] * sigmoid(shrink30_30[i]);
}

__global__ void expand32_32_kernel(
    const float* expand32_weight,
    const float* expand32_bias,
    const float* silu_31,
    float* expand32_32) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    expand32_weight += instance * 64;
    expand32_bias += instance * 16;
    silu_31 += instance * 8;
    expand32_32 += instance * 32;

    int row = i / 16, col = i % 16;
    float sum = expand32_bias[col];
    for (int k = 0; k < 4; ++k)
        sum += silu_31[row * 4 + k] * expand32_weight[col * 4 + k];
    expand32_32[i] = sum;
}

__global__ void gated_33_kernel(const float* silu_28, const float* expand32_32, float* gated_33) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    silu_28 += instance * 2048;
    expand32_32 += instance * 32;
    gated_33 += instance * 2048;

    gated_33[i] = silu_28[i] * sigmoid(expand32_32[i / 64]);
}

__global__ void conv34_34_kernel(
    const float* conv34_weight,
    const float* conv34_bias,
    const float* gated_33,
    float* conv34_34) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv34_weight += instance * 128;
    conv34_bias += instance * 8;
    gated_33 += instance * 2048;
    conv34_34 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv34_34[i] = convolution(i, gated_33, conv34_weight, conv34_bias, window, 16, 8, 1, false);
}

__global__ void residual_35_kernel(
    const float* residual_24,
    const float* conv34_34,
    float* residual_35) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_24 += instance * 1024;
    conv34_34 += instance * 1024;
    residual_35 += instance * 1024;

    residual_35[i] = residual_24[i] + conv34_34[i];
}

__global__ void conv36_36_kernel(
    const float* conv36_weight,
    const float* conv36_bias,
    const float* residual_35,
    float* conv36_36) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv36_weight += instance * 128;
    conv36_bias += instance * 16;
    residual_35 += instance * 1024;
    conv36_36 += instance * 2048;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv36_36[i] = convolution(i, residual_35, conv36_weight, conv36_bias, window, 8, 16, 1, false);
}

__global__ void silu_37_kernel(const float* conv36_36, float* silu_37) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv36_36 += instance * 2048;
    silu_37 += instance * 2048;

    silu_37[i] = conv36_36[i] * sigmoid(conv36_36[i]);
}

__global__ void conv38_38_kernel(
    const float* conv38_weight,
    const float* conv38_bias,
    const float* silu_37,
    float* conv38_38) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv38_weight += instance * 144;
    conv38_bias += instance * 16;
    silu_37 += instance * 2048;
    conv38_38 += instance * 2048;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv38_38[i] = convolution(i, silu_37, conv38_weight, conv38_bias, window, 16, 16, 16, false);
}

__global__ void silu_39_kernel(const float* conv38_38, float* silu_39) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv38_38 += instance * 2048;
    silu_39 += instance * 2048;

    silu_39[i] = conv38_38[i] * sigmoid(conv38_38[i]);
}

__global__ void pooled_40_kernel(const float* silu_39, float* pooled_40) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    silu_39 += instance * 2048;
    pooled_40 += instance * 32;

    Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                  {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
    pooled_40[i] = pool(i, silu_39, window, true);
}

__global__ void shrink41_41_kernel(
    const float* shrink41_weight,
    const float* shrink41_bias,
    const float* pooled_40,
    float* shrink41_41) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 8) return;
    shrink41_weight += instance * 64;
    shrink41_bias += instance * 4;
    pooled_40 += instance * 32;
    shrink41_41 += instance * 8;

    int row = i / 4, col = i % 4;
    float sum = shrink41_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += pooled_40[row * 16 + k] * shrink41_weight[col * 16 + k];
    shrink41_41[i] = sum;
}

__global__ void silu_42_kernel(const float* shrink41_41, float* silu_42) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 8) return;
    shrink41_41 += instance * 8;
    silu_42 += instance * 8;

    silu_42[i] = shrink41_41[i] * sigmoid(shrink41_41[i]);
}

__global__ void expand43_43_kernel(
    const float* expand43_weight,
    const float* expand43_bias,
    const float* silu_42,
    float* expand43_43) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    expand43_weight += instance * 64;
    expand43_bias += instance * 16;
    silu_42 += instance * 8;
    expand43_43 += instance * 32;

    int row = i / 16, col = i % 16;
    float sum = expand43_bias[col];
    for (int k = 0; k < 4; ++k)
        sum += silu_42[row * 4 + k] * expand43_weight[col * 4 + k];
    expand43_43[i] = sum;
}

__global__ void gated_44_kernel(const float* silu_39, const float* expand43_43, float* gated_44) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    silu_39 += instance * 2048;
    expand43_43 += instance * 32;
    gated_44 += instance * 2048;

    gated_44[i] = silu_39[i] * sigmoid(expand43_43[i / 64]);
}

__global__ void conv45_45_kernel(
    const float* conv45_weight,
    const float* conv45_bias,
    const float* gated_44,
    float* conv45_45) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv45_weight += instance * 128;
    conv45_bias += instance * 8;
    gated_44 += instance * 2048;
    conv45_45 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv45_45[i] = convolution(i, gated_44, conv45_weight, conv45_bias, window, 16, 8, 1, false);
}

__global__ void residual_46_kernel(
    const float* residual_35,
    const float* conv45_45,
    float* residual_46) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_35 += instance * 1024;
    conv45_45 += instance * 1024;
    residual_46 += instance * 1024;

    residual_46[i] = residual_35[i] + conv45_45[i];
}

__global__ void pooled_47_kernel(const float* residual_46, float* pooled_47) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    residual_46 += instance * 1024;
    pooled_47 += instance * 16;

    Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                  {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
    pooled_47[i] = pool(i, residual_46, window, true);
}

__global__ void classifier_48_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* pooled_47,
    float* classifier_48) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 20) return;
    classifier_weight += instance * 80;
    classifier_bias += instance * 10;
    pooled_47 += instance * 16;
    classifier_48 += instance * 20;

    int row = i / 10, col = i % 10;
    float sum = classifier_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += pooled_47[row * 8 + k] * classifier_weight[col * 8 + k];
    classifier_48[i] = sum;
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
    const float* conv14_weight = inputs[13].fp32();
    const float* conv14_bias = inputs[14].fp32();
    const float* conv16_weight = inputs[15].fp32();
    const float* conv16_bias = inputs[16].fp32();
    const float* shrink19_weight = inputs[17].fp32();
    const float* shrink19_bias = inputs[18].fp32();
    const float* expand21_weight = inputs[19].fp32();
    const float* expand21_bias = inputs[20].fp32();
    const float* conv23_weight = inputs[21].fp32();
    const float* conv23_bias = inputs[22].fp32();
    const float* conv25_weight = inputs[23].fp32();
    const float* conv25_bias = inputs[24].fp32();
    const float* conv27_weight = inputs[25].fp32();
    const float* conv27_bias = inputs[26].fp32();
    const float* shrink30_weight = inputs[27].fp32();
    const float* shrink30_bias = inputs[28].fp32();
    const float* expand32_weight = inputs[29].fp32();
    const float* expand32_bias = inputs[30].fp32();
    const float* conv34_weight = inputs[31].fp32();
    const float* conv34_bias = inputs[32].fp32();
    const float* conv36_weight = inputs[33].fp32();
    const float* conv36_bias = inputs[34].fp32();
    const float* conv38_weight = inputs[35].fp32();
    const float* conv38_bias = inputs[36].fp32();
    const float* shrink41_weight = inputs[37].fp32();
    const float* shrink41_bias = inputs[38].fp32();
    const float* expand43_weight = inputs[39].fp32();
    const float* expand43_bias = inputs[40].fp32();
    const float* conv45_weight = inputs[41].fp32();
    const float* conv45_bias = inputs[42].fp32();
    const float* classifier_weight = inputs[43].fp32();
    const float* classifier_bias = inputs[44].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 95568 * instances, stream) != cudaSuccess)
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

    float* residual_12 = scratch + 53328LL * instances;
    residual_12_kernel<<<16 * instances, 256, 0, stream>>>(relu_1, conv11_11, residual_12);

    float* pooled_13 = scratch + 57424LL * instances;
    pooled_13_kernel<<<4 * instances, 256, 0, stream>>>(residual_12, pooled_13);

    float* conv14_14 = scratch + 58448LL * instances;
    conv14_14_kernel<<<8 * instances, 256, 0, stream>>>(
        conv14_weight, conv14_bias, pooled_13, conv14_14);

    float* silu_15 = scratch + 60496LL * instances;
    silu_15_kernel<<<8 * instances, 256, 0, stream>>>(conv14_14, silu_15);

    float* conv16_16 = scratch + 62544LL * instances;
    conv16_16_kernel<<<8 * instances, 256, 0, stream>>>(
        conv16_weight, conv16_bias, silu_15, conv16_16);

    float* silu_17 = scratch + 64592LL * instances;
    silu_17_kernel<<<8 * instances, 256, 0, stream>>>(conv16_16, silu_17);

    float* pooled_18 = scratch + 66640LL * instances;
    pooled_18_kernel<<<instances, 32, 0, stream>>>(silu_17, pooled_18);

    float* shrink19_19 = scratch + 66672LL * instances;
    shrink19_19_kernel<<<instances, 32, 0, stream>>>(
        shrink19_weight, shrink19_bias, pooled_18, shrink19_19);

    float* silu_20 = scratch + 66680LL * instances;
    silu_20_kernel<<<instances, 32, 0, stream>>>(shrink19_19, silu_20);

    float* expand21_21 = scratch + 66688LL * instances;
    expand21_21_kernel<<<instances, 32, 0, stream>>>(
        expand21_weight, expand21_bias, silu_20, expand21_21);

    float* gated_22 = scratch + 66720LL * instances;
    gated_22_kernel<<<8 * instances, 256, 0, stream>>>(silu_17, expand21_21, gated_22);

    float* conv23_23 = scratch + 68768LL * instances;
    conv23_23_kernel<<<4 * instances, 256, 0, stream>>>(
        conv23_weight, conv23_bias, gated_22, conv23_23);

    float* residual_24 = scratch + 69792LL * instances;
    residual_24_kernel<<<4 * instances, 256, 0, stream>>>(pooled_13, conv23_23, residual_24);

    float* conv25_25 = scratch + 70816LL * instances;
    conv25_25_kernel<<<8 * instances, 256, 0, stream>>>(
        conv25_weight, conv25_bias, residual_24, conv25_25);

    float* silu_26 = scratch + 72864LL * instances;
    silu_26_kernel<<<8 * instances, 256, 0, stream>>>(conv25_25, silu_26);

    float* conv27_27 = scratch + 74912LL * instances;
    conv27_27_kernel<<<8 * instances, 256, 0, stream>>>(
        conv27_weight, conv27_bias, silu_26, conv27_27);

    float* silu_28 = scratch + 76960LL * instances;
    silu_28_kernel<<<8 * instances, 256, 0, stream>>>(conv27_27, silu_28);

    float* pooled_29 = scratch + 79008LL * instances;
    pooled_29_kernel<<<instances, 32, 0, stream>>>(silu_28, pooled_29);

    float* shrink30_30 = scratch + 79040LL * instances;
    shrink30_30_kernel<<<instances, 32, 0, stream>>>(
        shrink30_weight, shrink30_bias, pooled_29, shrink30_30);

    float* silu_31 = scratch + 79048LL * instances;
    silu_31_kernel<<<instances, 32, 0, stream>>>(shrink30_30, silu_31);

    float* expand32_32 = scratch + 79056LL * instances;
    expand32_32_kernel<<<instances, 32, 0, stream>>>(
        expand32_weight, expand32_bias, silu_31, expand32_32);

    float* gated_33 = scratch + 79088LL * instances;
    gated_33_kernel<<<8 * instances, 256, 0, stream>>>(silu_28, expand32_32, gated_33);

    float* conv34_34 = scratch + 81136LL * instances;
    conv34_34_kernel<<<4 * instances, 256, 0, stream>>>(
        conv34_weight, conv34_bias, gated_33, conv34_34);

    float* residual_35 = scratch + 82160LL * instances;
    residual_35_kernel<<<4 * instances, 256, 0, stream>>>(residual_24, conv34_34, residual_35);

    float* conv36_36 = scratch + 83184LL * instances;
    conv36_36_kernel<<<8 * instances, 256, 0, stream>>>(
        conv36_weight, conv36_bias, residual_35, conv36_36);

    float* silu_37 = scratch + 85232LL * instances;
    silu_37_kernel<<<8 * instances, 256, 0, stream>>>(conv36_36, silu_37);

    float* conv38_38 = scratch + 87280LL * instances;
    conv38_38_kernel<<<8 * instances, 256, 0, stream>>>(
        conv38_weight, conv38_bias, silu_37, conv38_38);

    float* silu_39 = scratch + 89328LL * instances;
    silu_39_kernel<<<8 * instances, 256, 0, stream>>>(conv38_38, silu_39);

    float* pooled_40 = scratch + 91376LL * instances;
    pooled_40_kernel<<<instances, 32, 0, stream>>>(silu_39, pooled_40);

    float* shrink41_41 = scratch + 91408LL * instances;
    shrink41_41_kernel<<<instances, 32, 0, stream>>>(
        shrink41_weight, shrink41_bias, pooled_40, shrink41_41);

    float* silu_42 = scratch + 91416LL * instances;
    silu_42_kernel<<<instances, 32, 0, stream>>>(shrink41_41, silu_42);

    float* expand43_43 = scratch + 91424LL * instances;
    expand43_43_kernel<<<instances, 32, 0, stream>>>(
        expand43_weight, expand43_bias, silu_42, expand43_43);

    float* gated_44 = scratch + 91456LL * instances;
    gated_44_kernel<<<8 * instances, 256, 0, stream>>>(silu_39, expand43_43, gated_44);

    float* conv45_45 = scratch + 93504LL * instances;
    conv45_45_kernel<<<4 * instances, 256, 0, stream>>>(
        conv45_weight, conv45_bias, gated_44, conv45_45);

    float* residual_46 = scratch + 94528LL * instances;
    residual_46_kernel<<<4 * instances, 256, 0, stream>>>(residual_35, conv45_45, residual_46);

    float* pooled_47 = scratch + 95552LL * instances;
    pooled_47_kernel<<<instances, 32, 0, stream>>>(residual_46, pooled_47);

    float* classifier_48 = output.fp32();
    classifier_48_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, pooled_47, classifier_48);
    cudaFreeAsync(scratch, stream);
}
