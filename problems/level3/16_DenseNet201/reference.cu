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

__global__ void relu_2_kernel(const float* relu_1, float* relu_2) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    relu_1 += instance * 4096;
    relu_2 += instance * 4096;

    relu_2[i] = fmaxf(relu_1[i], 0.f);
}

__global__ void conv3_3_kernel(
    const float* conv3_weight,
    const float* conv3_bias,
    const float* relu_2,
    float* conv3_3) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv3_weight += instance * 288;
    conv3_bias += instance * 4;
    relu_2 += instance * 4096;
    conv3_3 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv3_3[i] = convolution(i, relu_2, conv3_weight, conv3_bias, window, 8, 4, 1, false);
}

__global__ void concat_4_kernel(const float* relu_1, const float* conv3_3, float* concat_4) {
    int64_t instance = blockIdx.x / 24;
    int i = (blockIdx.x % 24) * blockDim.x + threadIdx.x;
    relu_1 += instance * 4096;
    conv3_3 += instance * 2048;
    concat_4 += instance * 6144;

    int batch = i / 3072, offset = i % 3072;
    concat_4[i] = offset < 2048 ? relu_1[batch * 2048 + offset] : conv3_3[batch * 1024 + offset - 2048];
}

__global__ void relu_5_kernel(const float* concat_4, float* relu_5) {
    int64_t instance = blockIdx.x / 24;
    int i = (blockIdx.x % 24) * blockDim.x + threadIdx.x;
    concat_4 += instance * 6144;
    relu_5 += instance * 6144;

    relu_5[i] = fmaxf(concat_4[i], 0.f);
}

__global__ void conv6_6_kernel(
    const float* conv6_weight,
    const float* conv6_bias,
    const float* relu_5,
    float* conv6_6) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv6_weight += instance * 432;
    conv6_bias += instance * 4;
    relu_5 += instance * 6144;
    conv6_6 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 12, 4, 1, false);
}

__global__ void concat_7_kernel(const float* concat_4, const float* conv6_6, float* concat_7) {
    int64_t instance = blockIdx.x / 32;
    int i = (blockIdx.x % 32) * blockDim.x + threadIdx.x;
    concat_4 += instance * 6144;
    conv6_6 += instance * 2048;
    concat_7 += instance * 8192;

    int batch = i / 4096, offset = i % 4096;
    concat_7[i] = offset < 3072 ? concat_4[batch * 3072 + offset] : conv6_6[batch * 1024 + offset - 3072];
}

__global__ void relu_8_kernel(const float* concat_7, float* relu_8) {
    int64_t instance = blockIdx.x / 32;
    int i = (blockIdx.x % 32) * blockDim.x + threadIdx.x;
    concat_7 += instance * 8192;
    relu_8 += instance * 8192;

    relu_8[i] = fmaxf(concat_7[i], 0.f);
}

__global__ void conv9_9_kernel(
    const float* conv9_weight,
    const float* conv9_bias,
    const float* relu_8,
    float* conv9_9) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv9_weight += instance * 576;
    conv9_bias += instance * 4;
    relu_8 += instance * 8192;
    conv9_9 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv9_9[i] = convolution(i, relu_8, conv9_weight, conv9_bias, window, 16, 4, 1, false);
}

__global__ void concat_10_kernel(const float* concat_7, const float* conv9_9, float* concat_10) {
    int64_t instance = blockIdx.x / 40;
    int i = (blockIdx.x % 40) * blockDim.x + threadIdx.x;
    concat_7 += instance * 8192;
    conv9_9 += instance * 2048;
    concat_10 += instance * 10240;

    int batch = i / 5120, offset = i % 5120;
    concat_10[i] = offset < 4096 ? concat_7[batch * 4096 + offset] : conv9_9[batch * 1024 + offset - 4096];
}

__global__ void conv11_11_kernel(
    const float* conv11_weight,
    const float* conv11_bias,
    const float* concat_10,
    float* conv11_11) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv11_weight += instance * 160;
    conv11_bias += instance * 8;
    concat_10 += instance * 10240;
    conv11_11 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv11_11[i] = convolution(i, concat_10, conv11_weight, conv11_bias, window, 20, 8, 1, false);
}

__global__ void relu_12_kernel(const float* conv11_11, float* relu_12) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv11_11 += instance * 4096;
    relu_12 += instance * 4096;

    relu_12[i] = fmaxf(conv11_11[i], 0.f);
}

__global__ void pooled_13_kernel(const float* relu_12, float* pooled_13) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    relu_12 += instance * 4096;
    pooled_13 += instance * 1024;

    Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_13[i] = pool(i, relu_12, window, true);
}

__global__ void relu_14_kernel(const float* pooled_13, float* relu_14) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    pooled_13 += instance * 1024;
    relu_14 += instance * 1024;

    relu_14[i] = fmaxf(pooled_13[i], 0.f);
}

__global__ void conv15_15_kernel(
    const float* conv15_weight,
    const float* conv15_bias,
    const float* relu_14,
    float* conv15_15) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv15_weight += instance * 288;
    conv15_bias += instance * 4;
    relu_14 += instance * 1024;
    conv15_15 += instance * 512;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv15_15[i] = convolution(i, relu_14, conv15_weight, conv15_bias, window, 8, 4, 1, false);
}

__global__ void concat_16_kernel(const float* pooled_13, const float* conv15_15, float* concat_16) {
    int64_t instance = blockIdx.x / 6;
    int i = (blockIdx.x % 6) * blockDim.x + threadIdx.x;
    pooled_13 += instance * 1024;
    conv15_15 += instance * 512;
    concat_16 += instance * 1536;

    int batch = i / 768, offset = i % 768;
    concat_16[i] = offset < 512 ? pooled_13[batch * 512 + offset] : conv15_15[batch * 256 + offset - 512];
}

__global__ void relu_17_kernel(const float* concat_16, float* relu_17) {
    int64_t instance = blockIdx.x / 6;
    int i = (blockIdx.x % 6) * blockDim.x + threadIdx.x;
    concat_16 += instance * 1536;
    relu_17 += instance * 1536;

    relu_17[i] = fmaxf(concat_16[i], 0.f);
}

__global__ void conv18_18_kernel(
    const float* conv18_weight,
    const float* conv18_bias,
    const float* relu_17,
    float* conv18_18) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv18_weight += instance * 432;
    conv18_bias += instance * 4;
    relu_17 += instance * 1536;
    conv18_18 += instance * 512;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv18_18[i] = convolution(i, relu_17, conv18_weight, conv18_bias, window, 12, 4, 1, false);
}

__global__ void concat_19_kernel(const float* concat_16, const float* conv18_18, float* concat_19) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    concat_16 += instance * 1536;
    conv18_18 += instance * 512;
    concat_19 += instance * 2048;

    int batch = i / 1024, offset = i % 1024;
    concat_19[i] = offset < 768 ? concat_16[batch * 768 + offset] : conv18_18[batch * 256 + offset - 768];
}

__global__ void relu_20_kernel(const float* concat_19, float* relu_20) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    concat_19 += instance * 2048;
    relu_20 += instance * 2048;

    relu_20[i] = fmaxf(concat_19[i], 0.f);
}

__global__ void conv21_21_kernel(
    const float* conv21_weight,
    const float* conv21_bias,
    const float* relu_20,
    float* conv21_21) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv21_weight += instance * 576;
    conv21_bias += instance * 4;
    relu_20 += instance * 2048;
    conv21_21 += instance * 512;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv21_21[i] = convolution(i, relu_20, conv21_weight, conv21_bias, window, 16, 4, 1, false);
}

__global__ void concat_22_kernel(const float* concat_19, const float* conv21_21, float* concat_22) {
    int64_t instance = blockIdx.x / 10;
    int i = (blockIdx.x % 10) * blockDim.x + threadIdx.x;
    concat_19 += instance * 2048;
    conv21_21 += instance * 512;
    concat_22 += instance * 2560;

    int batch = i / 1280, offset = i % 1280;
    concat_22[i] = offset < 1024 ? concat_19[batch * 1024 + offset] : conv21_21[batch * 256 + offset - 1024];
}

__global__ void relu_23_kernel(const float* concat_22, float* relu_23) {
    int64_t instance = blockIdx.x / 10;
    int i = (blockIdx.x % 10) * blockDim.x + threadIdx.x;
    concat_22 += instance * 2560;
    relu_23 += instance * 2560;

    relu_23[i] = fmaxf(concat_22[i], 0.f);
}

__global__ void conv24_24_kernel(
    const float* conv24_weight,
    const float* conv24_bias,
    const float* relu_23,
    float* conv24_24) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv24_weight += instance * 720;
    conv24_bias += instance * 4;
    relu_23 += instance * 2560;
    conv24_24 += instance * 512;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv24_24[i] = convolution(i, relu_23, conv24_weight, conv24_bias, window, 20, 4, 1, false);
}

__global__ void concat_25_kernel(const float* concat_22, const float* conv24_24, float* concat_25) {
    int64_t instance = blockIdx.x / 12;
    int i = (blockIdx.x % 12) * blockDim.x + threadIdx.x;
    concat_22 += instance * 2560;
    conv24_24 += instance * 512;
    concat_25 += instance * 3072;

    int batch = i / 1536, offset = i % 1536;
    concat_25[i] = offset < 1280 ? concat_22[batch * 1280 + offset] : conv24_24[batch * 256 + offset - 1280];
}

__global__ void relu_26_kernel(const float* concat_25, float* relu_26) {
    int64_t instance = blockIdx.x / 12;
    int i = (blockIdx.x % 12) * blockDim.x + threadIdx.x;
    concat_25 += instance * 3072;
    relu_26 += instance * 3072;

    relu_26[i] = fmaxf(concat_25[i], 0.f);
}

__global__ void conv27_27_kernel(
    const float* conv27_weight,
    const float* conv27_bias,
    const float* relu_26,
    float* conv27_27) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv27_weight += instance * 864;
    conv27_bias += instance * 4;
    relu_26 += instance * 3072;
    conv27_27 += instance * 512;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv27_27[i] = convolution(i, relu_26, conv27_weight, conv27_bias, window, 24, 4, 1, false);
}

__global__ void concat_28_kernel(const float* concat_25, const float* conv27_27, float* concat_28) {
    int64_t instance = blockIdx.x / 14;
    int i = (blockIdx.x % 14) * blockDim.x + threadIdx.x;
    concat_25 += instance * 3072;
    conv27_27 += instance * 512;
    concat_28 += instance * 3584;

    int batch = i / 1792, offset = i % 1792;
    concat_28[i] = offset < 1536 ? concat_25[batch * 1536 + offset] : conv27_27[batch * 256 + offset - 1536];
}

__global__ void pooled_29_kernel(const float* concat_28, float* pooled_29) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 56) return;
    concat_28 += instance * 3584;
    pooled_29 += instance * 56;

    Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                  {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
    pooled_29[i] = pool(i, concat_28, window, true);
}

__global__ void classifier_30_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* pooled_29,
    float* classifier_30) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 20) return;
    classifier_weight += instance * 280;
    classifier_bias += instance * 10;
    pooled_29 += instance * 56;
    classifier_30 += instance * 20;

    int row = i / 10, col = i % 10;
    float sum = classifier_bias[col];
    for (int k = 0; k < 28; ++k)
        sum += pooled_29[row * 28 + k] * classifier_weight[col * 28 + k];
    classifier_30[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* image = inputs[0].fp32();
    const float* conv0_weight = inputs[1].fp32();
    const float* conv0_bias = inputs[2].fp32();
    const float* conv3_weight = inputs[3].fp32();
    const float* conv3_bias = inputs[4].fp32();
    const float* conv6_weight = inputs[5].fp32();
    const float* conv6_bias = inputs[6].fp32();
    const float* conv9_weight = inputs[7].fp32();
    const float* conv9_bias = inputs[8].fp32();
    const float* conv11_weight = inputs[9].fp32();
    const float* conv11_bias = inputs[10].fp32();
    const float* conv15_weight = inputs[11].fp32();
    const float* conv15_bias = inputs[12].fp32();
    const float* conv18_weight = inputs[13].fp32();
    const float* conv18_bias = inputs[14].fp32();
    const float* conv21_weight = inputs[15].fp32();
    const float* conv21_bias = inputs[16].fp32();
    const float* conv24_weight = inputs[17].fp32();
    const float* conv24_bias = inputs[18].fp32();
    const float* conv27_weight = inputs[19].fp32();
    const float* conv27_bias = inputs[20].fp32();
    const float* classifier_weight = inputs[21].fp32();
    const float* classifier_bias = inputs[22].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 92216 * instances, stream) != cudaSuccess)
        return;

    float* conv0_0 = scratch;
    conv0_0_kernel<<<16 * instances, 256, 0, stream>>>(image, conv0_weight, conv0_bias, conv0_0);

    float* relu_1 = scratch + 4096LL * instances;
    relu_1_kernel<<<16 * instances, 256, 0, stream>>>(conv0_0, relu_1);

    float* relu_2 = scratch + 8192LL * instances;
    relu_2_kernel<<<16 * instances, 256, 0, stream>>>(relu_1, relu_2);

    float* conv3_3 = scratch + 12288LL * instances;
    conv3_3_kernel<<<8 * instances, 256, 0, stream>>>(conv3_weight, conv3_bias, relu_2, conv3_3);

    float* concat_4 = scratch + 14336LL * instances;
    concat_4_kernel<<<24 * instances, 256, 0, stream>>>(relu_1, conv3_3, concat_4);

    float* relu_5 = scratch + 20480LL * instances;
    relu_5_kernel<<<24 * instances, 256, 0, stream>>>(concat_4, relu_5);

    float* conv6_6 = scratch + 26624LL * instances;
    conv6_6_kernel<<<8 * instances, 256, 0, stream>>>(conv6_weight, conv6_bias, relu_5, conv6_6);

    float* concat_7 = scratch + 28672LL * instances;
    concat_7_kernel<<<32 * instances, 256, 0, stream>>>(concat_4, conv6_6, concat_7);

    float* relu_8 = scratch + 36864LL * instances;
    relu_8_kernel<<<32 * instances, 256, 0, stream>>>(concat_7, relu_8);

    float* conv9_9 = scratch + 45056LL * instances;
    conv9_9_kernel<<<8 * instances, 256, 0, stream>>>(conv9_weight, conv9_bias, relu_8, conv9_9);

    float* concat_10 = scratch + 47104LL * instances;
    concat_10_kernel<<<40 * instances, 256, 0, stream>>>(concat_7, conv9_9, concat_10);

    float* conv11_11 = scratch + 57344LL * instances;
    conv11_11_kernel<<<16 * instances, 256, 0, stream>>>(
        conv11_weight, conv11_bias, concat_10, conv11_11);

    float* relu_12 = scratch + 61440LL * instances;
    relu_12_kernel<<<16 * instances, 256, 0, stream>>>(conv11_11, relu_12);

    float* pooled_13 = scratch + 65536LL * instances;
    pooled_13_kernel<<<4 * instances, 256, 0, stream>>>(relu_12, pooled_13);

    float* relu_14 = scratch + 66560LL * instances;
    relu_14_kernel<<<4 * instances, 256, 0, stream>>>(pooled_13, relu_14);

    float* conv15_15 = scratch + 67584LL * instances;
    conv15_15_kernel<<<2 * instances, 256, 0, stream>>>(
        conv15_weight, conv15_bias, relu_14, conv15_15);

    float* concat_16 = scratch + 68096LL * instances;
    concat_16_kernel<<<6 * instances, 256, 0, stream>>>(pooled_13, conv15_15, concat_16);

    float* relu_17 = scratch + 69632LL * instances;
    relu_17_kernel<<<6 * instances, 256, 0, stream>>>(concat_16, relu_17);

    float* conv18_18 = scratch + 71168LL * instances;
    conv18_18_kernel<<<2 * instances, 256, 0, stream>>>(
        conv18_weight, conv18_bias, relu_17, conv18_18);

    float* concat_19 = scratch + 71680LL * instances;
    concat_19_kernel<<<8 * instances, 256, 0, stream>>>(concat_16, conv18_18, concat_19);

    float* relu_20 = scratch + 73728LL * instances;
    relu_20_kernel<<<8 * instances, 256, 0, stream>>>(concat_19, relu_20);

    float* conv21_21 = scratch + 75776LL * instances;
    conv21_21_kernel<<<2 * instances, 256, 0, stream>>>(
        conv21_weight, conv21_bias, relu_20, conv21_21);

    float* concat_22 = scratch + 76288LL * instances;
    concat_22_kernel<<<10 * instances, 256, 0, stream>>>(concat_19, conv21_21, concat_22);

    float* relu_23 = scratch + 78848LL * instances;
    relu_23_kernel<<<10 * instances, 256, 0, stream>>>(concat_22, relu_23);

    float* conv24_24 = scratch + 81408LL * instances;
    conv24_24_kernel<<<2 * instances, 256, 0, stream>>>(
        conv24_weight, conv24_bias, relu_23, conv24_24);

    float* concat_25 = scratch + 81920LL * instances;
    concat_25_kernel<<<12 * instances, 256, 0, stream>>>(concat_22, conv24_24, concat_25);

    float* relu_26 = scratch + 84992LL * instances;
    relu_26_kernel<<<12 * instances, 256, 0, stream>>>(concat_25, relu_26);

    float* conv27_27 = scratch + 88064LL * instances;
    conv27_27_kernel<<<2 * instances, 256, 0, stream>>>(
        conv27_weight, conv27_bias, relu_26, conv27_27);

    float* concat_28 = scratch + 88576LL * instances;
    concat_28_kernel<<<14 * instances, 256, 0, stream>>>(concat_25, conv27_27, concat_28);

    float* pooled_29 = scratch + 92160LL * instances;
    pooled_29_kernel<<<instances, 128, 0, stream>>>(concat_28, pooled_29);

    float* classifier_30 = output.fp32();
    classifier_30_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, pooled_29, classifier_30);
    cudaFreeAsync(scratch, stream);
}
