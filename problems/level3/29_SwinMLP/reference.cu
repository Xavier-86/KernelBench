#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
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

__device__ float normalize(const float* x, int count, int position, float eps) {
    double mean = reduce_mean(x, count, 1);
    double variance = 0;
    for (int j = 0; j < count; ++j) {
        double diff = x[j] - mean;
        variance += diff * diff;
    }
    return (x[position] - mean) / sqrt(variance / count + eps);
}

__device__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678f)); }

__global__ void conv0_0_kernel(
    const float* image,
    const float* conv0_weight,
    const float* conv0_bias,
    float* conv0_0) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    image += instance * 1536;
    conv0_weight += instance * 768;
    conv0_bias += instance * 16;
    conv0_0 += instance * 512;

    Window window{{1, 16, 16}, {1, 4, 4}, {1, 4, 4},
                  {1, 4, 4}, {0, 0, 0}, {1, 1, 1}};
    conv0_0[i] = convolution(i, image, conv0_weight, conv0_bias, window, 3, 16, 1, false);
}

__global__ void tokens_1_kernel(const float* conv0_0, float* tokens_1) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    conv0_0 += instance * 512;
    tokens_1 += instance * 512;

    tokens_1[i] = conv0_0[i / 256 * 256 + i % 16 * 16 + i / 16 % 16];
}

__global__ void window_mlp_2_kernel(const float* tokens_1, float* window_mlp_2) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    tokens_1 += instance * 512;
    window_mlp_2 += instance * 512;

    window_mlp_2[i] = tokens_1[i / 64 * 64 + i % 4 * 16 + i / 4 % 16];
}

__global__ void spatial_3_kernel(
    const float* spatial_weight,
    const float* spatial_bias,
    const float* window_mlp_2,
    float* spatial_3) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    spatial_weight += instance * 16;
    spatial_bias += instance * 4;
    window_mlp_2 += instance * 512;
    spatial_3 += instance * 512;

    int row = i / 4, col = i % 4;
    float sum = spatial_bias[col];
    for (int k = 0; k < 4; ++k)
        sum += window_mlp_2[row * 4 + k] * spatial_weight[col * 4 + k];
    spatial_3[i] = sum;
}

__global__ void restored_4_kernel(const float* spatial_3, float* restored_4) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    spatial_3 += instance * 512;
    restored_4 += instance * 512;

    restored_4[i] = spatial_3[i / 64 * 64 + i % 16 * 4 + i / 16 % 4];
}

__global__ void residual_5_kernel(const float* tokens_1, const float* restored_4, float* residual_5) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    tokens_1 += instance * 512;
    restored_4 += instance * 512;
    residual_5 += instance * 512;

    residual_5[i] = tokens_1[i] + restored_4[i];
}

__global__ void normalized_6_kernel(const float* residual_5, float* normalized_6) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    residual_5 += instance * 512;
    normalized_6 += instance * 512;

    normalized_6[i] = normalize(residual_5 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void up_7_kernel(
    const float* up_weight,
    const float* up_bias,
    const float* normalized_6,
    float* up_7) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    up_weight += instance * 512;
    up_bias += instance * 32;
    normalized_6 += instance * 512;
    up_7 += instance * 1024;

    int row = i / 32, col = i % 32;
    float sum = up_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_6[row * 16 + k] * up_weight[col * 16 + k];
    up_7[i] = sum;
}

__global__ void gelu_8_kernel(const float* up_7, float* gelu_8) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    up_7 += instance * 1024;
    gelu_8 += instance * 1024;

    gelu_8[i] = gelu(up_7[i]);
}

__global__ void down_9_kernel(
    const float* down_weight,
    const float* down_bias,
    const float* gelu_8,
    float* down_9) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    down_weight += instance * 512;
    down_bias += instance * 16;
    gelu_8 += instance * 1024;
    down_9 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = down_bias[col];
    for (int k = 0; k < 32; ++k)
        sum += gelu_8[row * 32 + k] * down_weight[col * 32 + k];
    down_9[i] = sum;
}

__global__ void residual_10_kernel(const float* residual_5, const float* down_9, float* residual_10) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    residual_5 += instance * 512;
    down_9 += instance * 512;
    residual_10 += instance * 512;

    residual_10[i] = residual_5[i] + down_9[i];
}

__global__ void mean_11_kernel(const float* residual_10, float* mean_11) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    residual_10 += instance * 512;
    mean_11 += instance * 32;

    mean_11[i] = reduce_mean(residual_10 + i / 16 * 256 + i % 16, 16, 16);
}

__global__ void classifier_12_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* mean_11,
    float* classifier_12) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 20) return;
    classifier_weight += instance * 160;
    classifier_bias += instance * 10;
    mean_11 += instance * 32;
    classifier_12 += instance * 20;

    int row = i / 10, col = i % 10;
    float sum = classifier_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += mean_11[row * 16 + k] * classifier_weight[col * 16 + k];
    classifier_12[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* image = inputs[0].fp32();
    const float* conv0_weight = inputs[1].fp32();
    const float* conv0_bias = inputs[2].fp32();
    const float* spatial_weight = inputs[3].fp32();
    const float* spatial_bias = inputs[4].fp32();
    const float* up_weight = inputs[5].fp32();
    const float* up_bias = inputs[6].fp32();
    const float* down_weight = inputs[7].fp32();
    const float* down_bias = inputs[8].fp32();
    const float* classifier_weight = inputs[9].fp32();
    const float* classifier_bias = inputs[10].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 6688 * instances, stream) != cudaSuccess)
        return;

    float* conv0_0 = scratch;
    conv0_0_kernel<<<2 * instances, 256, 0, stream>>>(image, conv0_weight, conv0_bias, conv0_0);

    float* tokens_1 = scratch + 512LL * instances;
    tokens_1_kernel<<<2 * instances, 256, 0, stream>>>(conv0_0, tokens_1);

    float* window_mlp_2 = scratch + 1024LL * instances;
    window_mlp_2_kernel<<<2 * instances, 256, 0, stream>>>(tokens_1, window_mlp_2);

    float* spatial_3 = scratch + 1536LL * instances;
    spatial_3_kernel<<<2 * instances, 256, 0, stream>>>(
        spatial_weight, spatial_bias, window_mlp_2, spatial_3);

    float* restored_4 = scratch + 2048LL * instances;
    restored_4_kernel<<<2 * instances, 256, 0, stream>>>(spatial_3, restored_4);

    float* residual_5 = scratch + 2560LL * instances;
    residual_5_kernel<<<2 * instances, 256, 0, stream>>>(tokens_1, restored_4, residual_5);

    float* normalized_6 = scratch + 3072LL * instances;
    normalized_6_kernel<<<2 * instances, 256, 0, stream>>>(residual_5, normalized_6);

    float* up_7 = scratch + 3584LL * instances;
    up_7_kernel<<<4 * instances, 256, 0, stream>>>(up_weight, up_bias, normalized_6, up_7);

    float* gelu_8 = scratch + 4608LL * instances;
    gelu_8_kernel<<<4 * instances, 256, 0, stream>>>(up_7, gelu_8);

    float* down_9 = scratch + 5632LL * instances;
    down_9_kernel<<<2 * instances, 256, 0, stream>>>(down_weight, down_bias, gelu_8, down_9);

    float* residual_10 = scratch + 6144LL * instances;
    residual_10_kernel<<<2 * instances, 256, 0, stream>>>(residual_5, down_9, residual_10);

    float* mean_11 = scratch + 6656LL * instances;
    mean_11_kernel<<<instances, 32, 0, stream>>>(residual_10, mean_11);

    float* classifier_12 = output.fp32();
    classifier_12_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, mean_11, classifier_12);
    cudaFreeAsync(scratch, stream);
}
