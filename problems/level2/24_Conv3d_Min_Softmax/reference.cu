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

__device__ double reduce_min(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] < x[best * stride]) best = j;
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

__global__ void convolution_kernel(
    const float* x,
    const float* conv_weight,
    const float* conv_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 188;
    int i = (blockIdx.x % 188) * blockDim.x + threadIdx.x;
    if (i >= 48000) return;
    x += instance * 10368;
    conv_weight += instance * 1944;
    conv_bias += instance * 24;
    convolution_out += instance * 48000;

    convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                3, 24, 1, false);
}

__global__ void min_kernel(const float* convolution_out, float* min_out) {
    int64_t instance = blockIdx.x / 19;
    int i = (blockIdx.x % 19) * blockDim.x + threadIdx.x;
    if (i >= 4800) return;
    convolution_out += instance * 48000;
    min_out += instance * 4800;

    min_out[i] = reduce_min(convolution_out + i / 100 * 1000 + i % 100, 10, 100);
}

__global__ void channel_softmax(const float* x, float* y, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int64_t start = i / 100 * 24 * 100 + i % 100;
    double log_sum = reduce_logsumexp(x + start, 24, 100);
    for (int c = 0; c < 24; ++c) {
        int64_t offset = start + c * 100;
        y[offset] = exp(x[offset] - log_sum);
    }
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 4800 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1944 ||
        inputs[2].count != 24) return;
    const float* x = inputs[0].fp32();  // [2, 3, 12, 12, 12]
    const float* conv_weight = inputs[1].fp32();  // [24, 3, 3, 3, 3]
    const float* conv_bias = inputs[2].fp32();  // [24]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 52800 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<188 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // min
    float* min_out = scratch + 48000LL * instances;
    min_kernel<<<19 * instances, 256, 0, stream>>>(convolution_out, min_out);

    // _softmax
    float* out = output.fp32();
    int64_t vectors = 200LL * instances;
    channel_softmax<<<(vectors + 255) / 256, 256, 0, stream>>>(min_out, out, vectors);
    cudaFreeAsync(scratch, stream);
}
