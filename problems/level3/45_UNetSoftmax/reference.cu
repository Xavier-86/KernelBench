#include "problem.cuh"

__device__ double reduce_logsumexp(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] > x[best * stride]) best = j;
    }
    double peak = x[best * stride];
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += exp(x[j * stride] - peak);
    return peak + log(sum);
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
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv5_weight += instance * 1152;
    conv5_bias += instance * 16;
    pooled_4 += instance * 1024;
    conv5_5 += instance * 2048;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv5_5[i] = convolution(i, pooled_4, conv5_weight, conv5_bias, window, 8, 16, 1, false);
}

__global__ void relu_6_kernel(const float* conv5_5, float* relu_6) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv5_5 += instance * 2048;
    relu_6 += instance * 2048;

    relu_6[i] = fmaxf(conv5_5[i], 0.f);
}

__global__ void upsampled_7_kernel(const float* relu_6, float* upsampled_7) {
    int64_t instance = blockIdx.x / 32;
    int i = (blockIdx.x % 32) * blockDim.x + threadIdx.x;
    relu_6 += instance * 2048;
    upsampled_7 += instance * 8192;

    upsampled_7[i] = relu_6[i / 256 * 64 + i / 32 % 8 * 8 + i % 16 / 2];
}

__global__ void concat_8_kernel(const float* relu_3, const float* upsampled_7, float* concat_8) {
    int64_t instance = blockIdx.x / 48;
    int i = (blockIdx.x % 48) * blockDim.x + threadIdx.x;
    relu_3 += instance * 4096;
    upsampled_7 += instance * 8192;
    concat_8 += instance * 12288;

    int batch = i / 6144, offset = i % 6144;
    concat_8[i] = offset < 2048 ? relu_3[batch * 2048 + offset] : upsampled_7[batch * 4096 + offset - 2048];
}

__global__ void conv9_9_kernel(
    const float* conv9_weight,
    const float* conv9_bias,
    const float* concat_8,
    float* conv9_9) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv9_weight += instance * 1728;
    conv9_bias += instance * 8;
    concat_8 += instance * 12288;
    conv9_9 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                  {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
    conv9_9[i] = convolution(i, concat_8, conv9_weight, conv9_bias, window, 24, 8, 1, false);
}

__global__ void relu_10_kernel(const float* conv9_9, float* relu_10) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv9_9 += instance * 4096;
    relu_10 += instance * 4096;

    relu_10[i] = fmaxf(conv9_9[i], 0.f);
}

__global__ void conv11_11_kernel(
    const float* conv11_weight,
    const float* conv11_bias,
    const float* relu_10,
    float* conv11_11) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv11_weight += instance * 32;
    conv11_bias += instance * 4;
    relu_10 += instance * 4096;
    conv11_11 += instance * 2048;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                  {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
    conv11_11[i] = convolution(i, relu_10, conv11_weight, conv11_bias, window, 8, 4, 1, false);
}

__global__ void probability_12_kernel(const float* conv11_11, float* probability_12) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    conv11_11 += instance * 2048;
    probability_12 += instance * 2048;

    probability_12[i] = exp(conv11_11[i] - reduce_logsumexp(conv11_11 + i - i / 256 % 4 * 256, 4, 256));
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
    const float* conv9_weight = inputs[7].fp32();
    const float* conv9_bias = inputs[8].fp32();
    const float* conv11_weight = inputs[9].fp32();
    const float* conv11_bias = inputs[10].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 52224 * instances, stream) != cudaSuccess)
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
    conv5_5_kernel<<<8 * instances, 256, 0, stream>>>(
        conv5_weight, conv5_bias, pooled_4, conv5_5);

    float* relu_6 = scratch + 19456LL * instances;
    relu_6_kernel<<<8 * instances, 256, 0, stream>>>(conv5_5, relu_6);

    float* upsampled_7 = scratch + 21504LL * instances;
    upsampled_7_kernel<<<32 * instances, 256, 0, stream>>>(relu_6, upsampled_7);

    float* concat_8 = scratch + 29696LL * instances;
    concat_8_kernel<<<48 * instances, 256, 0, stream>>>(relu_3, upsampled_7, concat_8);

    float* conv9_9 = scratch + 41984LL * instances;
    conv9_9_kernel<<<16 * instances, 256, 0, stream>>>(
        conv9_weight, conv9_bias, concat_8, conv9_9);

    float* relu_10 = scratch + 46080LL * instances;
    relu_10_kernel<<<16 * instances, 256, 0, stream>>>(conv9_9, relu_10);

    float* conv11_11 = scratch + 50176LL * instances;
    conv11_11_kernel<<<8 * instances, 256, 0, stream>>>(
        conv11_weight, conv11_bias, relu_10, conv11_11);

    float* probability_12 = output.fp32();
    probability_12_kernel<<<8 * instances, 256, 0, stream>>>(conv11_11, probability_12);
    cudaFreeAsync(scratch, stream);
}
