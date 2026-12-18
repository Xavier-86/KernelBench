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

__global__ void vision_query_2_kernel(
    const float* vision_query_weight,
    const float* vision_query_bias,
    const float* tokens_1,
    float* vision_query_2) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    vision_query_weight += instance * 256;
    vision_query_bias += instance * 16;
    tokens_1 += instance * 512;
    vision_query_2 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = vision_query_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += tokens_1[row * 16 + k] * vision_query_weight[col * 16 + k];
    vision_query_2[i] = sum;
}

__global__ void vision_key_3_kernel(
    const float* vision_key_weight,
    const float* vision_key_bias,
    const float* tokens_1,
    float* vision_key_3) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    vision_key_weight += instance * 256;
    vision_key_bias += instance * 16;
    tokens_1 += instance * 512;
    vision_key_3 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = vision_key_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += tokens_1[row * 16 + k] * vision_key_weight[col * 16 + k];
    vision_key_3[i] = sum;
}

__global__ void vision_value_4_kernel(
    const float* vision_value_weight,
    const float* vision_value_bias,
    const float* tokens_1,
    float* vision_value_4) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    vision_value_weight += instance * 256;
    vision_value_bias += instance * 16;
    tokens_1 += instance * 512;
    vision_value_4 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = vision_value_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += tokens_1[row * 16 + k] * vision_value_weight[col * 16 + k];
    vision_value_4[i] = sum;
}

__global__ void full_attention_5_kernel(
    const float* vision_query_2,
    const float* vision_key_3,
    const float* vision_value_4,
    float* full_attention_5) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    vision_query_2 += instance * 512;
    vision_key_3 += instance * 512;
    vision_value_4 += instance * 512;
    full_attention_5 += instance * 512;

    int feature = i % 8;
    int query = i - feature;
    int position = i / 16 % 16;
    float sum = 0;
    float peak = -__int_as_float(0x7f800000), total = 0;
    for (int j = 0; j < 16; ++j) {
        int key = query + (j - position) * 16;
        if (!(true)) continue;
        float score = 0;
        for (int k = 0; k < 8; ++k) score += vision_query_2[query + k] * vision_key_3[key + k];
        score *= rsqrtf(8.f);
        float next = fmaxf(peak, score);
        float factor = expf(peak - next);
        float weight = expf(score - next);
        sum = sum * factor + weight * vision_value_4[key + feature];
        total = total * factor + weight;
        peak = next;
    }
    full_attention_5[i] = sum / total;
}

__global__ void vision_projection_6_kernel(
    const float* vision_projection_weight,
    const float* vision_projection_bias,
    const float* full_attention_5,
    float* vision_projection_6) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    vision_projection_weight += instance * 256;
    vision_projection_bias += instance * 16;
    full_attention_5 += instance * 512;
    vision_projection_6 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = vision_projection_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += full_attention_5[row * 16 + k] * vision_projection_weight[col * 16 + k];
    vision_projection_6[i] = sum;
}

__global__ void residual_7_kernel(
    const float* tokens_1,
    const float* vision_projection_6,
    float* residual_7) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    tokens_1 += instance * 512;
    vision_projection_6 += instance * 512;
    residual_7 += instance * 512;

    residual_7[i] = tokens_1[i] + vision_projection_6[i];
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

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 3584 * instances, stream) != cudaSuccess)
        return;

    float* conv0_0 = scratch;
    conv0_0_kernel<<<2 * instances, 256, 0, stream>>>(image, conv0_weight, conv0_bias, conv0_0);

    float* tokens_1 = scratch + 512LL * instances;
    tokens_1_kernel<<<2 * instances, 256, 0, stream>>>(conv0_0, tokens_1);

    float* vision_query_2 = scratch + 1024LL * instances;
    vision_query_2_kernel<<<2 * instances, 256, 0, stream>>>(
        vision_query_weight, vision_query_bias, tokens_1, vision_query_2);

    float* vision_key_3 = scratch + 1536LL * instances;
    vision_key_3_kernel<<<2 * instances, 256, 0, stream>>>(
        vision_key_weight, vision_key_bias, tokens_1, vision_key_3);

    float* vision_value_4 = scratch + 2048LL * instances;
    vision_value_4_kernel<<<2 * instances, 256, 0, stream>>>(
        vision_value_weight, vision_value_bias, tokens_1, vision_value_4);

    float* full_attention_5 = scratch + 2560LL * instances;
    full_attention_5_kernel<<<2 * instances, 256, 0, stream>>>(
        vision_query_2, vision_key_3, vision_value_4, full_attention_5);

    float* vision_projection_6 = scratch + 3072LL * instances;
    vision_projection_6_kernel<<<2 * instances, 256, 0, stream>>>(
        vision_projection_weight, vision_projection_bias, full_attention_5, vision_projection_6);

    float* residual_7 = output.fp32();
    residual_7_kernel<<<2 * instances, 256, 0, stream>>>(
        tokens_1, vision_projection_6, residual_7);
    cudaFreeAsync(scratch, stream);
}
