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

__device__ double reduce_max(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] > x[best * stride]) best = j;
    }
    return x[best * stride];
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

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void convolution_kernel(
    const float* x,
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 1728;
    int i = (blockIdx.x % 1728) * blockDim.x + threadIdx.x;
    x += instance * 10368;
    conv_transpose_weight += instance * 1296;
    conv_transpose_bias += instance * 16;
    convolution_out += instance * 442368;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                3, 16, 1, true);
}

__global__ void max_pool3d_kernel(const float* convolution_out, float* max_pool3d_out) {
    int64_t instance = blockIdx.x / 216;
    int i = (blockIdx.x % 216) * blockDim.x + threadIdx.x;
    convolution_out += instance * 442368;
    max_pool3d_out += instance * 55296;

    max_pool3d_out[i] = pool(i, convolution_out, Window{{24, 24, 24}, {12, 12, 12}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
}

__global__ void sub_kernel(const float* subtract, const float* softmax_out, float* sub_out) {
    int64_t instance = blockIdx.x / 216;
    int i = (blockIdx.x % 216) * blockDim.x + threadIdx.x;
    subtract += instance * 16;
    softmax_out += instance * 55296;
    sub_out += instance * 55296;

    sub_out[i] = softmax_out[i] - subtract[i / 1728 % 16];
}

__global__ void sigmoid_kernel(const float* sub_out, float* sigmoid_out) {
    int64_t instance = blockIdx.x / 216;
    int i = (blockIdx.x % 216) * blockDim.x + threadIdx.x;
    sub_out += instance * 55296;
    sigmoid_out += instance * 55296;

    sigmoid_out[i] = sigmoid(sub_out[i]);
}

__global__ void mul_kernel(const float* sub_out, const float* sigmoid_out, float* mul_out) {
    int64_t instance = blockIdx.x / 216;
    int i = (blockIdx.x % 216) * blockDim.x + threadIdx.x;
    sub_out += instance * 55296;
    sigmoid_out += instance * 55296;
    mul_out += instance * 55296;

    mul_out[i] = sigmoid_out[i] * sub_out[i];
}

__global__ void output_kernel(const float* mul_out, float* out) {
    int64_t instance = blockIdx.x / 14;
    int i = (blockIdx.x % 14) * blockDim.x + threadIdx.x;
    if (i >= 3456) return;
    mul_out += instance * 55296;
    out += instance * 3456;

    out[i] = reduce_max(mul_out + i / 1728 * 27648 + i % 1728, 16, 1728);
}

__global__ void channel_softmax(const float* x, float* y, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int64_t start = i / 1728 * 16 * 1728 + i % 1728;
    double log_sum = reduce_logsumexp(x + start, 16, 1728);
    for (int c = 0; c < 16; ++c) {
        int64_t offset = start + c * 1728;
        y[offset] = exp(x[offset] - log_sum);
    }
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 3456 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 16 ||
        inputs[2].count != 1296 ||
        inputs[3].count != 16) return;
    const float* x = inputs[0].fp32();  // [2, 3, 12, 12, 12]
    const float* subtract = inputs[1].fp32();  // [16]
    const float* conv_transpose_weight = inputs[2].fp32();  // [3, 16, 3, 3, 3]
    const float* conv_transpose_bias = inputs[3].fp32();  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 718848 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<1728 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // max_pool3d_with_indices
    float* max_pool3d_out = scratch + 442368LL * instances;
    max_pool3d_kernel<<<216 * instances, 256, 0, stream>>>(convolution_out, max_pool3d_out);

    // _softmax
    float* softmax_out = scratch + 497664LL * instances;
    int64_t vectors = 3456LL * instances;
    channel_softmax<<<(vectors + 255) / 256, 256, 0, stream>>>(max_pool3d_out, softmax_out, vectors);

    // sub
    float* sub_out = scratch + 552960LL * instances;
    sub_kernel<<<216 * instances, 256, 0, stream>>>(subtract, softmax_out, sub_out);

    // sigmoid
    float* sigmoid_out = scratch + 608256LL * instances;
    sigmoid_kernel<<<216 * instances, 256, 0, stream>>>(sub_out, sigmoid_out);

    // mul
    float* mul_out = scratch + 663552LL * instances;
    mul_kernel<<<216 * instances, 256, 0, stream>>>(sub_out, sigmoid_out, mul_out);

    // max
    float* out = output.fp32();
    output_kernel<<<14 * instances, 256, 0, stream>>>(mul_out, out);
    cudaFreeAsync(scratch, stream);
}
