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
    const float* relu_3,
    float* conv4_4) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv4_weight += instance * 144;
    conv4_bias += instance * 4;
    relu_3 += instance * 2048;
    conv4_4 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 4, 4, 1, false);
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
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv6_weight += instance * 32;
    conv6_bias += instance * 8;
    relu_5 += instance * 2048;
    conv6_6 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 4, 8, 1, false);
}

__global__ void residual_7_kernel(const float* relu_1, const float* conv6_6, float* residual_7) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    relu_1 += instance * 4096;
    conv6_6 += instance * 4096;
    residual_7 += instance * 4096;

    residual_7[i] = relu_1[i] + conv6_6[i];
}

__global__ void relu_8_kernel(const float* residual_7, float* relu_8) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    residual_7 += instance * 4096;
    relu_8 += instance * 4096;

    relu_8[i] = fmaxf(residual_7[i], 0.f);
}

__global__ void conv9_9_kernel(
    const float* conv9_weight,
    const float* conv9_bias,
    const float* relu_8,
    float* conv9_9) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv9_weight += instance * 32;
    conv9_bias += instance * 4;
    relu_8 += instance * 4096;
    conv9_9 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv9_9[i] = convolution(i, relu_8, conv9_weight, conv9_bias, window, 8, 4, 1, false);
}

__global__ void relu_10_kernel(const float* conv9_9, float* relu_10) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv9_9 += instance * 2048;
    relu_10 += instance * 2048;

    relu_10[i] = fmaxf(conv9_9[i], 0.f);
}

__global__ void conv11_11_kernel(
    const float* conv11_weight,
    const float* conv11_bias,
    const float* relu_10,
    float* conv11_11) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv11_weight += instance * 144;
    conv11_bias += instance * 4;
    relu_10 += instance * 2048;
    conv11_11 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv11_11[i] = convolution(i, relu_10, conv11_weight, conv11_bias, window, 4, 4, 1, false);
}

__global__ void relu_12_kernel(const float* conv11_11, float* relu_12) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv11_11 += instance * 2048;
    relu_12 += instance * 2048;

    relu_12[i] = fmaxf(conv11_11[i], 0.f);
}

__global__ void conv13_13_kernel(
    const float* conv13_weight,
    const float* conv13_bias,
    const float* relu_12,
    float* conv13_13) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv13_weight += instance * 32;
    conv13_bias += instance * 8;
    relu_12 += instance * 2048;
    conv13_13 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv13_13[i] = convolution(i, relu_12, conv13_weight, conv13_bias, window, 4, 8, 1, false);
}

__global__ void residual_14_kernel(const float* relu_8, const float* conv13_13, float* residual_14) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    relu_8 += instance * 4096;
    conv13_13 += instance * 4096;
    residual_14 += instance * 4096;

    residual_14[i] = relu_8[i] + conv13_13[i];
}

__global__ void relu_15_kernel(const float* residual_14, float* relu_15) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    residual_14 += instance * 4096;
    relu_15 += instance * 4096;

    relu_15[i] = fmaxf(residual_14[i], 0.f);
}

__global__ void pooled_16_kernel(const float* relu_15, float* pooled_16) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    relu_15 += instance * 4096;
    pooled_16 += instance * 1024;

    Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_16[i] = pool(i, relu_15, window, false);
}

__global__ void conv17_17_kernel(
    const float* conv17_weight,
    const float* conv17_bias,
    const float* pooled_16,
    float* conv17_17) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv17_weight += instance * 32;
    conv17_bias += instance * 4;
    pooled_16 += instance * 1024;
    conv17_17 += instance * 512;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv17_17[i] = convolution(i, pooled_16, conv17_weight, conv17_bias, window, 8, 4, 1, false);
}

__global__ void relu_18_kernel(const float* conv17_17, float* relu_18) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv17_17 += instance * 512;
    relu_18 += instance * 512;

    relu_18[i] = fmaxf(conv17_17[i], 0.f);
}

__global__ void conv19_19_kernel(
    const float* conv19_weight,
    const float* conv19_bias,
    const float* relu_18,
    float* conv19_19) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv19_weight += instance * 144;
    conv19_bias += instance * 4;
    relu_18 += instance * 512;
    conv19_19 += instance * 512;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv19_19[i] = convolution(i, relu_18, conv19_weight, conv19_bias, window, 4, 4, 1, false);
}

__global__ void relu_20_kernel(const float* conv19_19, float* relu_20) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv19_19 += instance * 512;
    relu_20 += instance * 512;

    relu_20[i] = fmaxf(conv19_19[i], 0.f);
}

__global__ void conv21_21_kernel(
    const float* conv21_weight,
    const float* conv21_bias,
    const float* relu_20,
    float* conv21_21) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv21_weight += instance * 32;
    conv21_bias += instance * 8;
    relu_20 += instance * 512;
    conv21_21 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv21_21[i] = convolution(i, relu_20, conv21_weight, conv21_bias, window, 4, 8, 1, false);
}

__global__ void residual_22_kernel(const float* pooled_16, const float* conv21_21, float* residual_22) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    pooled_16 += instance * 1024;
    conv21_21 += instance * 1024;
    residual_22 += instance * 1024;

    residual_22[i] = pooled_16[i] + conv21_21[i];
}

__global__ void relu_23_kernel(const float* residual_22, float* relu_23) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_22 += instance * 1024;
    relu_23 += instance * 1024;

    relu_23[i] = fmaxf(residual_22[i], 0.f);
}

__global__ void conv24_24_kernel(
    const float* conv24_weight,
    const float* conv24_bias,
    const float* relu_23,
    float* conv24_24) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv24_weight += instance * 32;
    conv24_bias += instance * 4;
    relu_23 += instance * 1024;
    conv24_24 += instance * 512;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv24_24[i] = convolution(i, relu_23, conv24_weight, conv24_bias, window, 8, 4, 1, false);
}

__global__ void relu_25_kernel(const float* conv24_24, float* relu_25) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv24_24 += instance * 512;
    relu_25 += instance * 512;

    relu_25[i] = fmaxf(conv24_24[i], 0.f);
}

__global__ void conv26_26_kernel(
    const float* conv26_weight,
    const float* conv26_bias,
    const float* relu_25,
    float* conv26_26) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv26_weight += instance * 144;
    conv26_bias += instance * 4;
    relu_25 += instance * 512;
    conv26_26 += instance * 512;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv26_26[i] = convolution(i, relu_25, conv26_weight, conv26_bias, window, 4, 4, 1, false);
}

__global__ void relu_27_kernel(const float* conv26_26, float* relu_27) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv26_26 += instance * 512;
    relu_27 += instance * 512;

    relu_27[i] = fmaxf(conv26_26[i], 0.f);
}

__global__ void conv28_28_kernel(
    const float* conv28_weight,
    const float* conv28_bias,
    const float* relu_27,
    float* conv28_28) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv28_weight += instance * 32;
    conv28_bias += instance * 8;
    relu_27 += instance * 512;
    conv28_28 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv28_28[i] = convolution(i, relu_27, conv28_weight, conv28_bias, window, 4, 8, 1, false);
}

__global__ void residual_29_kernel(const float* relu_23, const float* conv28_28, float* residual_29) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    relu_23 += instance * 1024;
    conv28_28 += instance * 1024;
    residual_29 += instance * 1024;

    residual_29[i] = relu_23[i] + conv28_28[i];
}

__global__ void relu_30_kernel(const float* residual_29, float* relu_30) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_29 += instance * 1024;
    relu_30 += instance * 1024;

    relu_30[i] = fmaxf(residual_29[i], 0.f);
}

__global__ void pooled_31_kernel(const float* relu_30, float* pooled_31) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    relu_30 += instance * 1024;
    pooled_31 += instance * 256;

    Window window{{1, 8, 8}, {1, 4, 4}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_31[i] = pool(i, relu_30, window, false);
}

__global__ void conv32_32_kernel(
    const float* conv32_weight,
    const float* conv32_bias,
    const float* pooled_31,
    float* conv32_32) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv32_weight += instance * 32;
    conv32_bias += instance * 4;
    pooled_31 += instance * 256;
    conv32_32 += instance * 128;

    Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv32_32[i] = convolution(i, pooled_31, conv32_weight, conv32_bias, window, 8, 4, 1, false);
}

__global__ void relu_33_kernel(const float* conv32_32, float* relu_33) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv32_32 += instance * 128;
    relu_33 += instance * 128;

    relu_33[i] = fmaxf(conv32_32[i], 0.f);
}

__global__ void conv34_34_kernel(
    const float* conv34_weight,
    const float* conv34_bias,
    const float* relu_33,
    float* conv34_34) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv34_weight += instance * 144;
    conv34_bias += instance * 4;
    relu_33 += instance * 128;
    conv34_34 += instance * 128;

    Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv34_34[i] = convolution(i, relu_33, conv34_weight, conv34_bias, window, 4, 4, 1, false);
}

__global__ void relu_35_kernel(const float* conv34_34, float* relu_35) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv34_34 += instance * 128;
    relu_35 += instance * 128;

    relu_35[i] = fmaxf(conv34_34[i], 0.f);
}

__global__ void conv36_36_kernel(
    const float* conv36_weight,
    const float* conv36_bias,
    const float* relu_35,
    float* conv36_36) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv36_weight += instance * 32;
    conv36_bias += instance * 8;
    relu_35 += instance * 128;
    conv36_36 += instance * 256;

    Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv36_36[i] = convolution(i, relu_35, conv36_weight, conv36_bias, window, 4, 8, 1, false);
}

__global__ void residual_37_kernel(const float* pooled_31, const float* conv36_36, float* residual_37) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    pooled_31 += instance * 256;
    conv36_36 += instance * 256;
    residual_37 += instance * 256;

    residual_37[i] = pooled_31[i] + conv36_36[i];
}

__global__ void relu_38_kernel(const float* residual_37, float* relu_38) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    residual_37 += instance * 256;
    relu_38 += instance * 256;

    relu_38[i] = fmaxf(residual_37[i], 0.f);
}

__global__ void conv39_39_kernel(
    const float* conv39_weight,
    const float* conv39_bias,
    const float* relu_38,
    float* conv39_39) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv39_weight += instance * 32;
    conv39_bias += instance * 4;
    relu_38 += instance * 256;
    conv39_39 += instance * 128;

    Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv39_39[i] = convolution(i, relu_38, conv39_weight, conv39_bias, window, 8, 4, 1, false);
}

__global__ void relu_40_kernel(const float* conv39_39, float* relu_40) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv39_39 += instance * 128;
    relu_40 += instance * 128;

    relu_40[i] = fmaxf(conv39_39[i], 0.f);
}

__global__ void conv41_41_kernel(
    const float* conv41_weight,
    const float* conv41_bias,
    const float* relu_40,
    float* conv41_41) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv41_weight += instance * 144;
    conv41_bias += instance * 4;
    relu_40 += instance * 128;
    conv41_41 += instance * 128;

    Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv41_41[i] = convolution(i, relu_40, conv41_weight, conv41_bias, window, 4, 4, 1, false);
}

__global__ void relu_42_kernel(const float* conv41_41, float* relu_42) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv41_41 += instance * 128;
    relu_42 += instance * 128;

    relu_42[i] = fmaxf(conv41_41[i], 0.f);
}

__global__ void conv43_43_kernel(
    const float* conv43_weight,
    const float* conv43_bias,
    const float* relu_42,
    float* conv43_43) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv43_weight += instance * 32;
    conv43_bias += instance * 8;
    relu_42 += instance * 128;
    conv43_43 += instance * 256;

    Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv43_43[i] = convolution(i, relu_42, conv43_weight, conv43_bias, window, 4, 8, 1, false);
}

__global__ void residual_44_kernel(const float* relu_38, const float* conv43_43, float* residual_44) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    relu_38 += instance * 256;
    conv43_43 += instance * 256;
    residual_44 += instance * 256;

    residual_44[i] = relu_38[i] + conv43_43[i];
}

__global__ void relu_45_kernel(const float* residual_44, float* relu_45) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    residual_44 += instance * 256;
    relu_45 += instance * 256;

    relu_45[i] = fmaxf(residual_44[i], 0.f);
}

__global__ void pooled_46_kernel(const float* relu_45, float* pooled_46) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    relu_45 += instance * 256;
    pooled_46 += instance * 64;

    Window window{{1, 4, 4}, {1, 2, 2}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_46[i] = pool(i, relu_45, window, false);
}

__global__ void conv47_47_kernel(
    const float* conv47_weight,
    const float* conv47_bias,
    const float* pooled_46,
    float* conv47_47) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv47_weight += instance * 32;
    conv47_bias += instance * 4;
    pooled_46 += instance * 64;
    conv47_47 += instance * 32;

    Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv47_47[i] = convolution(i, pooled_46, conv47_weight, conv47_bias, window, 8, 4, 1, false);
}

__global__ void relu_48_kernel(const float* conv47_47, float* relu_48) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv47_47 += instance * 32;
    relu_48 += instance * 32;

    relu_48[i] = fmaxf(conv47_47[i], 0.f);
}

__global__ void conv49_49_kernel(
    const float* conv49_weight,
    const float* conv49_bias,
    const float* relu_48,
    float* conv49_49) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv49_weight += instance * 144;
    conv49_bias += instance * 4;
    relu_48 += instance * 32;
    conv49_49 += instance * 32;

    Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv49_49[i] = convolution(i, relu_48, conv49_weight, conv49_bias, window, 4, 4, 1, false);
}

__global__ void relu_50_kernel(const float* conv49_49, float* relu_50) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv49_49 += instance * 32;
    relu_50 += instance * 32;

    relu_50[i] = fmaxf(conv49_49[i], 0.f);
}

__global__ void conv51_51_kernel(
    const float* conv51_weight,
    const float* conv51_bias,
    const float* relu_50,
    float* conv51_51) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    conv51_weight += instance * 32;
    conv51_bias += instance * 8;
    relu_50 += instance * 32;
    conv51_51 += instance * 64;

    Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv51_51[i] = convolution(i, relu_50, conv51_weight, conv51_bias, window, 4, 8, 1, false);
}

__global__ void residual_52_kernel(const float* pooled_46, const float* conv51_51, float* residual_52) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    pooled_46 += instance * 64;
    conv51_51 += instance * 64;
    residual_52 += instance * 64;

    residual_52[i] = pooled_46[i] + conv51_51[i];
}

__global__ void relu_53_kernel(const float* residual_52, float* relu_53) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    residual_52 += instance * 64;
    relu_53 += instance * 64;

    relu_53[i] = fmaxf(residual_52[i], 0.f);
}

__global__ void conv54_54_kernel(
    const float* conv54_weight,
    const float* conv54_bias,
    const float* relu_53,
    float* conv54_54) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv54_weight += instance * 32;
    conv54_bias += instance * 4;
    relu_53 += instance * 64;
    conv54_54 += instance * 32;

    Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv54_54[i] = convolution(i, relu_53, conv54_weight, conv54_bias, window, 8, 4, 1, false);
}

__global__ void relu_55_kernel(const float* conv54_54, float* relu_55) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv54_54 += instance * 32;
    relu_55 += instance * 32;

    relu_55[i] = fmaxf(conv54_54[i], 0.f);
}

__global__ void conv56_56_kernel(
    const float* conv56_weight,
    const float* conv56_bias,
    const float* relu_55,
    float* conv56_56) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv56_weight += instance * 144;
    conv56_bias += instance * 4;
    relu_55 += instance * 32;
    conv56_56 += instance * 32;

    Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv56_56[i] = convolution(i, relu_55, conv56_weight, conv56_bias, window, 4, 4, 1, false);
}

__global__ void relu_57_kernel(const float* conv56_56, float* relu_57) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    conv56_56 += instance * 32;
    relu_57 += instance * 32;

    relu_57[i] = fmaxf(conv56_56[i], 0.f);
}

__global__ void conv58_58_kernel(
    const float* conv58_weight,
    const float* conv58_bias,
    const float* relu_57,
    float* conv58_58) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    conv58_weight += instance * 32;
    conv58_bias += instance * 8;
    relu_57 += instance * 32;
    conv58_58 += instance * 64;

    Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv58_58[i] = convolution(i, relu_57, conv58_weight, conv58_bias, window, 4, 8, 1, false);
}

__global__ void residual_59_kernel(const float* relu_53, const float* conv58_58, float* residual_59) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    relu_53 += instance * 64;
    conv58_58 += instance * 64;
    residual_59 += instance * 64;

    residual_59[i] = relu_53[i] + conv58_58[i];
}

__global__ void relu_60_kernel(const float* residual_59, float* relu_60) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    residual_59 += instance * 64;
    relu_60 += instance * 64;

    relu_60[i] = fmaxf(residual_59[i], 0.f);
}

__global__ void pooled_61_kernel(const float* relu_60, float* pooled_61) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    relu_60 += instance * 64;
    pooled_61 += instance * 16;

    Window window{{1, 2, 2}, {1, 1, 1}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_61[i] = pool(i, relu_60, window, true);
}

__global__ void classifier_62_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* pooled_61,
    float* classifier_62) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 20) return;
    classifier_weight += instance * 80;
    classifier_bias += instance * 10;
    pooled_61 += instance * 16;
    classifier_62 += instance * 20;

    int row = i / 10, col = i % 10;
    float sum = classifier_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += pooled_61[row * 8 + k] * classifier_weight[col * 8 + k];
    classifier_62[i] = sum;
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
    const float* conv9_weight = inputs[9].fp32();
    const float* conv9_bias = inputs[10].fp32();
    const float* conv11_weight = inputs[11].fp32();
    const float* conv11_bias = inputs[12].fp32();
    const float* conv13_weight = inputs[13].fp32();
    const float* conv13_bias = inputs[14].fp32();
    const float* conv17_weight = inputs[15].fp32();
    const float* conv17_bias = inputs[16].fp32();
    const float* conv19_weight = inputs[17].fp32();
    const float* conv19_bias = inputs[18].fp32();
    const float* conv21_weight = inputs[19].fp32();
    const float* conv21_bias = inputs[20].fp32();
    const float* conv24_weight = inputs[21].fp32();
    const float* conv24_bias = inputs[22].fp32();
    const float* conv26_weight = inputs[23].fp32();
    const float* conv26_bias = inputs[24].fp32();
    const float* conv28_weight = inputs[25].fp32();
    const float* conv28_bias = inputs[26].fp32();
    const float* conv32_weight = inputs[27].fp32();
    const float* conv32_bias = inputs[28].fp32();
    const float* conv34_weight = inputs[29].fp32();
    const float* conv34_bias = inputs[30].fp32();
    const float* conv36_weight = inputs[31].fp32();
    const float* conv36_bias = inputs[32].fp32();
    const float* conv39_weight = inputs[33].fp32();
    const float* conv39_bias = inputs[34].fp32();
    const float* conv41_weight = inputs[35].fp32();
    const float* conv41_bias = inputs[36].fp32();
    const float* conv43_weight = inputs[37].fp32();
    const float* conv43_bias = inputs[38].fp32();
    const float* conv47_weight = inputs[39].fp32();
    const float* conv47_bias = inputs[40].fp32();
    const float* conv49_weight = inputs[41].fp32();
    const float* conv49_bias = inputs[42].fp32();
    const float* conv51_weight = inputs[43].fp32();
    const float* conv51_bias = inputs[44].fp32();
    const float* conv54_weight = inputs[45].fp32();
    const float* conv54_bias = inputs[46].fp32();
    const float* conv56_weight = inputs[47].fp32();
    const float* conv56_bias = inputs[48].fp32();
    const float* conv58_weight = inputs[49].fp32();
    const float* conv58_bias = inputs[50].fp32();
    const float* classifier_weight = inputs[51].fp32();
    const float* classifier_bias = inputs[52].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 63952 * instances, stream) != cudaSuccess)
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
    conv4_4_kernel<<<8 * instances, 256, 0, stream>>>(conv4_weight, conv4_bias, relu_3, conv4_4);

    float* relu_5 = scratch + 14336LL * instances;
    relu_5_kernel<<<8 * instances, 256, 0, stream>>>(conv4_4, relu_5);

    float* conv6_6 = scratch + 16384LL * instances;
    conv6_6_kernel<<<16 * instances, 256, 0, stream>>>(conv6_weight, conv6_bias, relu_5, conv6_6);

    float* residual_7 = scratch + 20480LL * instances;
    residual_7_kernel<<<16 * instances, 256, 0, stream>>>(relu_1, conv6_6, residual_7);

    float* relu_8 = scratch + 24576LL * instances;
    relu_8_kernel<<<16 * instances, 256, 0, stream>>>(residual_7, relu_8);

    float* conv9_9 = scratch + 28672LL * instances;
    conv9_9_kernel<<<8 * instances, 256, 0, stream>>>(conv9_weight, conv9_bias, relu_8, conv9_9);

    float* relu_10 = scratch + 30720LL * instances;
    relu_10_kernel<<<8 * instances, 256, 0, stream>>>(conv9_9, relu_10);

    float* conv11_11 = scratch + 32768LL * instances;
    conv11_11_kernel<<<8 * instances, 256, 0, stream>>>(
        conv11_weight, conv11_bias, relu_10, conv11_11);

    float* relu_12 = scratch + 34816LL * instances;
    relu_12_kernel<<<8 * instances, 256, 0, stream>>>(conv11_11, relu_12);

    float* conv13_13 = scratch + 36864LL * instances;
    conv13_13_kernel<<<16 * instances, 256, 0, stream>>>(
        conv13_weight, conv13_bias, relu_12, conv13_13);

    float* residual_14 = scratch + 40960LL * instances;
    residual_14_kernel<<<16 * instances, 256, 0, stream>>>(relu_8, conv13_13, residual_14);

    float* relu_15 = scratch + 45056LL * instances;
    relu_15_kernel<<<16 * instances, 256, 0, stream>>>(residual_14, relu_15);

    float* pooled_16 = scratch + 49152LL * instances;
    pooled_16_kernel<<<4 * instances, 256, 0, stream>>>(relu_15, pooled_16);

    float* conv17_17 = scratch + 50176LL * instances;
    conv17_17_kernel<<<2 * instances, 256, 0, stream>>>(
        conv17_weight, conv17_bias, pooled_16, conv17_17);

    float* relu_18 = scratch + 50688LL * instances;
    relu_18_kernel<<<2 * instances, 256, 0, stream>>>(conv17_17, relu_18);

    float* conv19_19 = scratch + 51200LL * instances;
    conv19_19_kernel<<<2 * instances, 256, 0, stream>>>(
        conv19_weight, conv19_bias, relu_18, conv19_19);

    float* relu_20 = scratch + 51712LL * instances;
    relu_20_kernel<<<2 * instances, 256, 0, stream>>>(conv19_19, relu_20);

    float* conv21_21 = scratch + 52224LL * instances;
    conv21_21_kernel<<<4 * instances, 256, 0, stream>>>(
        conv21_weight, conv21_bias, relu_20, conv21_21);

    float* residual_22 = scratch + 53248LL * instances;
    residual_22_kernel<<<4 * instances, 256, 0, stream>>>(pooled_16, conv21_21, residual_22);

    float* relu_23 = scratch + 54272LL * instances;
    relu_23_kernel<<<4 * instances, 256, 0, stream>>>(residual_22, relu_23);

    float* conv24_24 = scratch + 55296LL * instances;
    conv24_24_kernel<<<2 * instances, 256, 0, stream>>>(
        conv24_weight, conv24_bias, relu_23, conv24_24);

    float* relu_25 = scratch + 55808LL * instances;
    relu_25_kernel<<<2 * instances, 256, 0, stream>>>(conv24_24, relu_25);

    float* conv26_26 = scratch + 56320LL * instances;
    conv26_26_kernel<<<2 * instances, 256, 0, stream>>>(
        conv26_weight, conv26_bias, relu_25, conv26_26);

    float* relu_27 = scratch + 56832LL * instances;
    relu_27_kernel<<<2 * instances, 256, 0, stream>>>(conv26_26, relu_27);

    float* conv28_28 = scratch + 57344LL * instances;
    conv28_28_kernel<<<4 * instances, 256, 0, stream>>>(
        conv28_weight, conv28_bias, relu_27, conv28_28);

    float* residual_29 = scratch + 58368LL * instances;
    residual_29_kernel<<<4 * instances, 256, 0, stream>>>(relu_23, conv28_28, residual_29);

    float* relu_30 = scratch + 59392LL * instances;
    relu_30_kernel<<<4 * instances, 256, 0, stream>>>(residual_29, relu_30);

    float* pooled_31 = scratch + 60416LL * instances;
    pooled_31_kernel<<<instances, 256, 0, stream>>>(relu_30, pooled_31);

    float* conv32_32 = scratch + 60672LL * instances;
    conv32_32_kernel<<<instances, 128, 0, stream>>>(
        conv32_weight, conv32_bias, pooled_31, conv32_32);

    float* relu_33 = scratch + 60800LL * instances;
    relu_33_kernel<<<instances, 128, 0, stream>>>(conv32_32, relu_33);

    float* conv34_34 = scratch + 60928LL * instances;
    conv34_34_kernel<<<instances, 128, 0, stream>>>(
        conv34_weight, conv34_bias, relu_33, conv34_34);

    float* relu_35 = scratch + 61056LL * instances;
    relu_35_kernel<<<instances, 128, 0, stream>>>(conv34_34, relu_35);

    float* conv36_36 = scratch + 61184LL * instances;
    conv36_36_kernel<<<instances, 256, 0, stream>>>(
        conv36_weight, conv36_bias, relu_35, conv36_36);

    float* residual_37 = scratch + 61440LL * instances;
    residual_37_kernel<<<instances, 256, 0, stream>>>(pooled_31, conv36_36, residual_37);

    float* relu_38 = scratch + 61696LL * instances;
    relu_38_kernel<<<instances, 256, 0, stream>>>(residual_37, relu_38);

    float* conv39_39 = scratch + 61952LL * instances;
    conv39_39_kernel<<<instances, 128, 0, stream>>>(
        conv39_weight, conv39_bias, relu_38, conv39_39);

    float* relu_40 = scratch + 62080LL * instances;
    relu_40_kernel<<<instances, 128, 0, stream>>>(conv39_39, relu_40);

    float* conv41_41 = scratch + 62208LL * instances;
    conv41_41_kernel<<<instances, 128, 0, stream>>>(
        conv41_weight, conv41_bias, relu_40, conv41_41);

    float* relu_42 = scratch + 62336LL * instances;
    relu_42_kernel<<<instances, 128, 0, stream>>>(conv41_41, relu_42);

    float* conv43_43 = scratch + 62464LL * instances;
    conv43_43_kernel<<<instances, 256, 0, stream>>>(
        conv43_weight, conv43_bias, relu_42, conv43_43);

    float* residual_44 = scratch + 62720LL * instances;
    residual_44_kernel<<<instances, 256, 0, stream>>>(relu_38, conv43_43, residual_44);

    float* relu_45 = scratch + 62976LL * instances;
    relu_45_kernel<<<instances, 256, 0, stream>>>(residual_44, relu_45);

    float* pooled_46 = scratch + 63232LL * instances;
    pooled_46_kernel<<<instances, 128, 0, stream>>>(relu_45, pooled_46);

    float* conv47_47 = scratch + 63296LL * instances;
    conv47_47_kernel<<<instances, 32, 0, stream>>>(
        conv47_weight, conv47_bias, pooled_46, conv47_47);

    float* relu_48 = scratch + 63328LL * instances;
    relu_48_kernel<<<instances, 32, 0, stream>>>(conv47_47, relu_48);

    float* conv49_49 = scratch + 63360LL * instances;
    conv49_49_kernel<<<instances, 32, 0, stream>>>(
        conv49_weight, conv49_bias, relu_48, conv49_49);

    float* relu_50 = scratch + 63392LL * instances;
    relu_50_kernel<<<instances, 32, 0, stream>>>(conv49_49, relu_50);

    float* conv51_51 = scratch + 63424LL * instances;
    conv51_51_kernel<<<instances, 128, 0, stream>>>(
        conv51_weight, conv51_bias, relu_50, conv51_51);

    float* residual_52 = scratch + 63488LL * instances;
    residual_52_kernel<<<instances, 128, 0, stream>>>(pooled_46, conv51_51, residual_52);

    float* relu_53 = scratch + 63552LL * instances;
    relu_53_kernel<<<instances, 128, 0, stream>>>(residual_52, relu_53);

    float* conv54_54 = scratch + 63616LL * instances;
    conv54_54_kernel<<<instances, 32, 0, stream>>>(
        conv54_weight, conv54_bias, relu_53, conv54_54);

    float* relu_55 = scratch + 63648LL * instances;
    relu_55_kernel<<<instances, 32, 0, stream>>>(conv54_54, relu_55);

    float* conv56_56 = scratch + 63680LL * instances;
    conv56_56_kernel<<<instances, 32, 0, stream>>>(
        conv56_weight, conv56_bias, relu_55, conv56_56);

    float* relu_57 = scratch + 63712LL * instances;
    relu_57_kernel<<<instances, 32, 0, stream>>>(conv56_56, relu_57);

    float* conv58_58 = scratch + 63744LL * instances;
    conv58_58_kernel<<<instances, 128, 0, stream>>>(
        conv58_weight, conv58_bias, relu_57, conv58_58);

    float* residual_59 = scratch + 63808LL * instances;
    residual_59_kernel<<<instances, 128, 0, stream>>>(relu_53, conv58_58, residual_59);

    float* relu_60 = scratch + 63872LL * instances;
    relu_60_kernel<<<instances, 128, 0, stream>>>(residual_59, relu_60);

    float* pooled_61 = scratch + 63936LL * instances;
    pooled_61_kernel<<<instances, 32, 0, stream>>>(relu_60, pooled_61);

    float* classifier_62 = output.fp32();
    classifier_62_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, pooled_61, classifier_62);
    cudaFreeAsync(scratch, stream);
}
