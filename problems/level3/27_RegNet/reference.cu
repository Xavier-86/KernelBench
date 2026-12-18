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
    conv4_weight += instance * 72;
    conv4_bias += instance * 4;
    relu_3 += instance * 2048;
    conv4_4 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 4, 4, 2, false);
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
    conv11_weight += instance * 72;
    conv11_bias += instance * 4;
    relu_10 += instance * 2048;
    conv11_11 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv11_11[i] = convolution(i, relu_10, conv11_weight, conv11_bias, window, 4, 4, 2, false);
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
    conv19_weight += instance * 72;
    conv19_bias += instance * 4;
    relu_18 += instance * 512;
    conv19_19 += instance * 512;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv19_19[i] = convolution(i, relu_18, conv19_weight, conv19_bias, window, 4, 4, 2, false);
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

__global__ void pooled_24_kernel(const float* relu_23, float* pooled_24) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 16) return;
    relu_23 += instance * 1024;
    pooled_24 += instance * 16;

    Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                  {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
    pooled_24[i] = pool(i, relu_23, window, true);
}

__global__ void classifier_25_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* pooled_24,
    float* classifier_25) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 20) return;
    classifier_weight += instance * 80;
    classifier_bias += instance * 10;
    pooled_24 += instance * 16;
    classifier_25 += instance * 20;

    int row = i / 10, col = i % 10;
    float sum = classifier_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += pooled_24[row * 8 + k] * classifier_weight[col * 8 + k];
    classifier_25[i] = sum;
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
    const float* classifier_weight = inputs[21].fp32();
    const float* classifier_bias = inputs[22].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 55312 * instances, stream) != cudaSuccess)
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

    float* pooled_24 = scratch + 55296LL * instances;
    pooled_24_kernel<<<instances, 32, 0, stream>>>(relu_23, pooled_24);

    float* classifier_25 = output.fp32();
    classifier_25_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, pooled_24, classifier_25);
    cudaFreeAsync(scratch, stream);
}
