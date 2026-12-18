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

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void convolution_kernel(
    const float* x,
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 6912;
    int i = (blockIdx.x % 6912) * blockDim.x + threadIdx.x;
    x += instance * 110592;
    conv_transpose_weight += instance * 55296;
    conv_transpose_bias += instance * 64;
    convolution_out += instance * 1769472;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                32, 64, 1, true);
}

__global__ void output_kernel(const float* softmax_out, float* out) {
    int64_t instance = blockIdx.x / 6912;
    int i = (blockIdx.x % 6912) * blockDim.x + threadIdx.x;
    softmax_out += instance * 1769472;
    out += instance * 1769472;

    out[i] = sigmoid(softmax_out[i]);
}

__global__ void channel_softmax(const float* x, float* y, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int64_t start = i / 13824 * 64 * 13824 + i % 13824;
    double log_sum = reduce_logsumexp(x + start, 64, 13824);
    for (int c = 0; c < 64; ++c) {
        int64_t offset = start + c * 13824;
        y[offset] = exp(x[offset] - log_sum);
    }
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 1769472 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 55296 ||
        inputs[2].count != 64) return;
    const float* x = inputs[0].fp32();  // [2, 32, 12, 12, 12]
    const float* conv_transpose_weight = inputs[1].fp32();  // [32, 64, 3, 3, 3]
    const float* conv_transpose_bias = inputs[2].fp32();  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 3538944 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<6912 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // _softmax
    float* softmax_out = scratch + 1769472LL * instances;
    int64_t vectors = 27648LL * instances;
    channel_softmax<<<(vectors + 255) / 256, 256, 0, stream>>>(convolution_out, softmax_out, vectors);

    // sigmoid
    float* out = output.fp32();
    output_kernel<<<6912 * instances, 256, 0, stream>>>(softmax_out, out);
    cudaFreeAsync(scratch, stream);
}
