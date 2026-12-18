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

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 36864 * instances, stream) != cudaSuccess)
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

    float* relu_9 = output.fp32();
    relu_9_kernel<<<16 * instances, 256, 0, stream>>>(residual_8, relu_9);
    cudaFreeAsync(scratch, stream);
}
