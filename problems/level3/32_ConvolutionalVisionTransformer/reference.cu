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

__global__ void normalized_2_kernel(const float* tokens_1, float* normalized_2) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    tokens_1 += instance * 512;
    normalized_2 += instance * 512;

    normalized_2[i] = normalize(tokens_1 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void vision_query_3_kernel(
    const float* vision_query_weight,
    const float* vision_query_bias,
    const float* normalized_2,
    float* vision_query_3) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    vision_query_weight += instance * 256;
    vision_query_bias += instance * 16;
    normalized_2 += instance * 512;
    vision_query_3 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = vision_query_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_2[row * 16 + k] * vision_query_weight[col * 16 + k];
    vision_query_3[i] = sum;
}

__global__ void vision_key_4_kernel(
    const float* vision_key_weight,
    const float* vision_key_bias,
    const float* normalized_2,
    float* vision_key_4) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    vision_key_weight += instance * 256;
    vision_key_bias += instance * 16;
    normalized_2 += instance * 512;
    vision_key_4 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = vision_key_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_2[row * 16 + k] * vision_key_weight[col * 16 + k];
    vision_key_4[i] = sum;
}

__global__ void vision_value_5_kernel(
    const float* vision_value_weight,
    const float* vision_value_bias,
    const float* normalized_2,
    float* vision_value_5) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    vision_value_weight += instance * 256;
    vision_value_bias += instance * 16;
    normalized_2 += instance * 512;
    vision_value_5 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = vision_value_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_2[row * 16 + k] * vision_value_weight[col * 16 + k];
    vision_value_5[i] = sum;
}

__global__ void full_attention_6_kernel(
    const float* vision_query_3,
    const float* vision_key_4,
    const float* vision_value_5,
    float* full_attention_6) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    vision_query_3 += instance * 512;
    vision_key_4 += instance * 512;
    vision_value_5 += instance * 512;
    full_attention_6 += instance * 512;

    int feature = i % 8;
    int query = i - feature;
    int position = i / 16 % 16;
    float sum = 0;
    float peak = -__int_as_float(0x7f800000), total = 0;
    for (int j = 0; j < 16; ++j) {
        int key = query + (j - position) * 16;
        if (!(true)) continue;
        float score = 0;
        for (int k = 0; k < 8; ++k) score += vision_query_3[query + k] * vision_key_4[key + k];
        score *= rsqrtf(8.f);
        float next = fmaxf(peak, score);
        float factor = expf(peak - next);
        float weight = expf(score - next);
        sum = sum * factor + weight * vision_value_5[key + feature];
        total = total * factor + weight;
        peak = next;
    }
    full_attention_6[i] = sum / total;
}

__global__ void vision_projection_7_kernel(
    const float* vision_projection_weight,
    const float* vision_projection_bias,
    const float* full_attention_6,
    float* vision_projection_7) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    vision_projection_weight += instance * 256;
    vision_projection_bias += instance * 16;
    full_attention_6 += instance * 512;
    vision_projection_7 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = vision_projection_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += full_attention_6[row * 16 + k] * vision_projection_weight[col * 16 + k];
    vision_projection_7[i] = sum;
}

__global__ void residual_8_kernel(
    const float* tokens_1,
    const float* vision_projection_7,
    float* residual_8) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    tokens_1 += instance * 512;
    vision_projection_7 += instance * 512;
    residual_8 += instance * 512;

    residual_8[i] = tokens_1[i] + vision_projection_7[i];
}

__global__ void normalized_9_kernel(const float* residual_8, float* normalized_9) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    residual_8 += instance * 512;
    normalized_9 += instance * 512;

    normalized_9[i] = normalize(residual_8 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void vision_up_10_kernel(
    const float* vision_up_weight,
    const float* vision_up_bias,
    const float* normalized_9,
    float* vision_up_10) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    vision_up_weight += instance * 512;
    vision_up_bias += instance * 32;
    normalized_9 += instance * 512;
    vision_up_10 += instance * 1024;

    int row = i / 32, col = i % 32;
    float sum = vision_up_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_9[row * 16 + k] * vision_up_weight[col * 16 + k];
    vision_up_10[i] = sum;
}

__global__ void gelu_11_kernel(const float* vision_up_10, float* gelu_11) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    vision_up_10 += instance * 1024;
    gelu_11 += instance * 1024;

    gelu_11[i] = gelu(vision_up_10[i]);
}

__global__ void vision_down_12_kernel(
    const float* vision_down_weight,
    const float* vision_down_bias,
    const float* gelu_11,
    float* vision_down_12) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    vision_down_weight += instance * 512;
    vision_down_bias += instance * 16;
    gelu_11 += instance * 1024;
    vision_down_12 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = vision_down_bias[col];
    for (int k = 0; k < 32; ++k)
        sum += gelu_11[row * 32 + k] * vision_down_weight[col * 32 + k];
    vision_down_12[i] = sum;
}

__global__ void residual_13_kernel(
    const float* residual_8,
    const float* vision_down_12,
    float* residual_13) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    residual_8 += instance * 512;
    vision_down_12 += instance * 512;
    residual_13 += instance * 512;

    residual_13[i] = residual_8[i] + vision_down_12[i];
}

__global__ void mean_14_kernel(const float* residual_13, float* mean_14) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    residual_13 += instance * 512;
    mean_14 += instance * 32;

    mean_14[i] = reduce_mean(residual_13 + i / 16 * 256 + i % 16, 16, 16);
}

__global__ void classifier_15_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* mean_14,
    float* classifier_15) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 20) return;
    classifier_weight += instance * 160;
    classifier_bias += instance * 10;
    mean_14 += instance * 32;
    classifier_15 += instance * 20;

    int row = i / 10, col = i % 10;
    float sum = classifier_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += mean_14[row * 16 + k] * classifier_weight[col * 16 + k];
    classifier_15[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* image = inputs[0].fp32();
    const float* conv0_weight = inputs[1].fp32();
    const float* conv0_bias = inputs[2].fp32();
    const float* vision_query_weight = inputs[3].fp32();
    const float* vision_query_bias = inputs[4].fp32();
    const float* vision_key_weight = inputs[5].fp32();
    const float* vision_key_bias = inputs[6].fp32();
    const float* vision_value_weight = inputs[7].fp32();
    const float* vision_value_bias = inputs[8].fp32();
    const float* vision_projection_weight = inputs[9].fp32();
    const float* vision_projection_bias = inputs[10].fp32();
    const float* vision_up_weight = inputs[11].fp32();
    const float* vision_up_bias = inputs[12].fp32();
    const float* vision_down_weight = inputs[13].fp32();
    const float* vision_down_bias = inputs[14].fp32();
    const float* classifier_weight = inputs[15].fp32();
    const float* classifier_bias = inputs[16].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 8224 * instances, stream) != cudaSuccess)
        return;

    float* conv0_0 = scratch;
    conv0_0_kernel<<<2 * instances, 256, 0, stream>>>(image, conv0_weight, conv0_bias, conv0_0);

    float* tokens_1 = scratch + 512LL * instances;
    tokens_1_kernel<<<2 * instances, 256, 0, stream>>>(conv0_0, tokens_1);

    float* normalized_2 = scratch + 1024LL * instances;
    normalized_2_kernel<<<2 * instances, 256, 0, stream>>>(tokens_1, normalized_2);

    float* vision_query_3 = scratch + 1536LL * instances;
    vision_query_3_kernel<<<2 * instances, 256, 0, stream>>>(
        vision_query_weight, vision_query_bias, normalized_2, vision_query_3);

    float* vision_key_4 = scratch + 2048LL * instances;
    vision_key_4_kernel<<<2 * instances, 256, 0, stream>>>(
        vision_key_weight, vision_key_bias, normalized_2, vision_key_4);

    float* vision_value_5 = scratch + 2560LL * instances;
    vision_value_5_kernel<<<2 * instances, 256, 0, stream>>>(
        vision_value_weight, vision_value_bias, normalized_2, vision_value_5);

    float* full_attention_6 = scratch + 3072LL * instances;
    full_attention_6_kernel<<<2 * instances, 256, 0, stream>>>(
        vision_query_3, vision_key_4, vision_value_5, full_attention_6);

    float* vision_projection_7 = scratch + 3584LL * instances;
    vision_projection_7_kernel<<<2 * instances, 256, 0, stream>>>(
        vision_projection_weight, vision_projection_bias, full_attention_6, vision_projection_7);

    float* residual_8 = scratch + 4096LL * instances;
    residual_8_kernel<<<2 * instances, 256, 0, stream>>>(
        tokens_1, vision_projection_7, residual_8);

    float* normalized_9 = scratch + 4608LL * instances;
    normalized_9_kernel<<<2 * instances, 256, 0, stream>>>(residual_8, normalized_9);

    float* vision_up_10 = scratch + 5120LL * instances;
    vision_up_10_kernel<<<4 * instances, 256, 0, stream>>>(
        vision_up_weight, vision_up_bias, normalized_9, vision_up_10);

    float* gelu_11 = scratch + 6144LL * instances;
    gelu_11_kernel<<<4 * instances, 256, 0, stream>>>(vision_up_10, gelu_11);

    float* vision_down_12 = scratch + 7168LL * instances;
    vision_down_12_kernel<<<2 * instances, 256, 0, stream>>>(
        vision_down_weight, vision_down_bias, gelu_11, vision_down_12);

    float* residual_13 = scratch + 7680LL * instances;
    residual_13_kernel<<<2 * instances, 256, 0, stream>>>(
        residual_8, vision_down_12, residual_13);

    float* mean_14 = scratch + 8192LL * instances;
    mean_14_kernel<<<instances, 32, 0, stream>>>(residual_13, mean_14);

    float* classifier_15 = output.fp32();
    classifier_15_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, mean_14, classifier_15);
    cudaFreeAsync(scratch, stream);
}
