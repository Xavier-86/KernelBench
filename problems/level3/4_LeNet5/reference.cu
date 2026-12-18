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
    conv0_weight += instance * 600;
    conv0_bias += instance * 8;
    conv0_0 += instance * 4096;

    Window window{{1, 16, 16}, {1, 16, 16}, {1, 5, 5},
                  {1, 1, 1}, {0, 2, 2}, {1, 1, 1}};
    conv0_0[i] = convolution(i, image, conv0_weight, conv0_bias, window, 3, 8, 1, false);
}

__global__ void relu_1_kernel(const float* conv0_0, float* relu_1) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    conv0_0 += instance * 4096;
    relu_1 += instance * 4096;

    relu_1[i] = fmaxf(conv0_0[i], 0.f);
}

__global__ void pooled_2_kernel(const float* relu_1, float* pooled_2) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    relu_1 += instance * 4096;
    pooled_2 += instance * 1024;

    Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_2[i] = pool(i, relu_1, window, false);
}

__global__ void conv3_3_kernel(
    const float* conv3_weight,
    const float* conv3_bias,
    const float* pooled_2,
    float* conv3_3) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv3_weight += instance * 1600;
    conv3_bias += instance * 8;
    pooled_2 += instance * 1024;
    conv3_3 += instance * 1024;

    Window window{{1, 8, 8}, {1, 8, 8}, {1, 5, 5},
                  {1, 1, 1}, {0, 2, 2}, {1, 1, 1}};
    conv3_3[i] = convolution(i, pooled_2, conv3_weight, conv3_bias, window, 8, 8, 1, false);
}

__global__ void relu_4_kernel(const float* conv3_3, float* relu_4) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    conv3_3 += instance * 1024;
    relu_4 += instance * 1024;

    relu_4[i] = fmaxf(conv3_3[i], 0.f);
}

__global__ void pooled_5_kernel(const float* relu_4, float* pooled_5) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    relu_4 += instance * 1024;
    pooled_5 += instance * 256;

    Window window{{1, 8, 8}, {1, 4, 4}, {1, 2, 2},
                  {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
    pooled_5[i] = pool(i, relu_4, window, false);
}

__global__ void hidden_6_kernel(
    const float* hidden_weight,
    const float* hidden_bias,
    const float* pooled_5,
    float* hidden_6) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    hidden_weight += instance * 2048;
    hidden_bias += instance * 16;
    pooled_5 += instance * 256;
    hidden_6 += instance * 32;

    int row = i / 16, col = i % 16;
    float sum = hidden_bias[col];
    for (int k = 0; k < 128; ++k)
        sum += pooled_5[row * 128 + k] * hidden_weight[col * 128 + k];
    hidden_6[i] = sum;
}

__global__ void relu_7_kernel(const float* hidden_6, float* relu_7) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    hidden_6 += instance * 32;
    relu_7 += instance * 32;

    relu_7[i] = fmaxf(hidden_6[i], 0.f);
}

__global__ void classifier_8_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* relu_7,
    float* classifier_8) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 20) return;
    classifier_weight += instance * 160;
    classifier_bias += instance * 10;
    relu_7 += instance * 32;
    classifier_8 += instance * 20;

    int row = i / 10, col = i % 10;
    float sum = classifier_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += relu_7[row * 16 + k] * classifier_weight[col * 16 + k];
    classifier_8[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* image = inputs[0].fp32();
    const float* conv0_weight = inputs[1].fp32();
    const float* conv0_bias = inputs[2].fp32();
    const float* conv3_weight = inputs[3].fp32();
    const float* conv3_bias = inputs[4].fp32();
    const float* hidden_weight = inputs[5].fp32();
    const float* hidden_bias = inputs[6].fp32();
    const float* classifier_weight = inputs[7].fp32();
    const float* classifier_bias = inputs[8].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 11584 * instances, stream) != cudaSuccess)
        return;

    float* conv0_0 = scratch;
    conv0_0_kernel<<<16 * instances, 256, 0, stream>>>(image, conv0_weight, conv0_bias, conv0_0);

    float* relu_1 = scratch + 4096LL * instances;
    relu_1_kernel<<<16 * instances, 256, 0, stream>>>(conv0_0, relu_1);

    float* pooled_2 = scratch + 8192LL * instances;
    pooled_2_kernel<<<4 * instances, 256, 0, stream>>>(relu_1, pooled_2);

    float* conv3_3 = scratch + 9216LL * instances;
    conv3_3_kernel<<<4 * instances, 256, 0, stream>>>(
        conv3_weight, conv3_bias, pooled_2, conv3_3);

    float* relu_4 = scratch + 10240LL * instances;
    relu_4_kernel<<<4 * instances, 256, 0, stream>>>(conv3_3, relu_4);

    float* pooled_5 = scratch + 11264LL * instances;
    pooled_5_kernel<<<instances, 256, 0, stream>>>(relu_4, pooled_5);

    float* hidden_6 = scratch + 11520LL * instances;
    hidden_6_kernel<<<instances, 32, 0, stream>>>(hidden_weight, hidden_bias, pooled_5, hidden_6);

    float* relu_7 = scratch + 11552LL * instances;
    relu_7_kernel<<<instances, 32, 0, stream>>>(hidden_6, relu_7);

    float* classifier_8 = output.fp32();
    classifier_8_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, relu_7, classifier_8);
    cudaFreeAsync(scratch, stream);
}
