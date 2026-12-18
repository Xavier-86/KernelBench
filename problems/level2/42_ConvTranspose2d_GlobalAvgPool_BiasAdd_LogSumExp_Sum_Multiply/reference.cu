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

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
}

__device__ double reduce_sum(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum;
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

__global__ void convolution_kernel(
    const float* x,
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 196;
    int i = (blockIdx.x % 196) * blockDim.x + threadIdx.x;
    x += instance * 18432;
    conv_transpose_weight += instance * 73728;
    conv_transpose_bias += instance * 128;
    convolution_out += instance * 50176;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{1, 12, 12}, {1, 14, 14}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                64, 128, 1, true);
}

__global__ void mean_kernel(const float* convolution_out, float* mean_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    convolution_out += instance * 50176;
    mean_out += instance * 256;

    mean_out[i] = reduce_mean(convolution_out + i / 1 * 196 + i % 1, 196, 1);
}

__global__ void add_kernel(const float* bias, const float* mean_out, float* add_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    bias += instance * 128;
    mean_out += instance * 256;
    add_out += instance * 256;

    add_out[i] = mean_out[i] + bias[i / 1 % 128];
}

__global__ void logsumexp_kernel(const float* add_out, float* logsumexp_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    add_out += instance * 256;
    logsumexp_out += instance * 2;

    logsumexp_out[i] = reduce_logsumexp(add_out + i / 1 * 128 + i % 1, 128, 1);
}

__global__ void sum_kernel(const float* logsumexp_out, float* sum_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    logsumexp_out += instance * 2;
    sum_out += instance * 2;

    sum_out[i] = reduce_sum(logsumexp_out + i / 1 * 1 + i % 1, 1, 1);
}

__global__ void output_kernel(const float* sum_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    sum_out += instance * 2;
    out += instance * 2;

    out[i] = sum_out[i] * 10.0f;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 128 ||
        inputs[2].count != 73728 ||
        inputs[3].count != 128) return;
    const float* x = inputs[0].fp32();  // [2, 64, 12, 12]
    const float* bias = inputs[1].fp32();  // [128, 1, 1]
    const float* conv_transpose_weight = inputs[2].fp32();  // [64, 128, 3, 3]
    const float* conv_transpose_bias = inputs[3].fp32();  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 50692 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<196 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // mean
    float* mean_out = scratch + 50176LL * instances;
    mean_kernel<<<instances, 256, 0, stream>>>(convolution_out, mean_out);

    // add
    float* add_out = scratch + 50432LL * instances;
    add_kernel<<<instances, 256, 0, stream>>>(bias, mean_out, add_out);

    // logsumexp
    float* logsumexp_out = scratch + 50688LL * instances;
    logsumexp_kernel<<<instances, 32, 0, stream>>>(add_out, logsumexp_out);

    // sum
    float* sum_out = scratch + 50690LL * instances;
    sum_kernel<<<instances, 32, 0, stream>>>(logsumexp_out, sum_out);

    // mul
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(sum_out, out);
    cudaFreeAsync(scratch, stream);
}
