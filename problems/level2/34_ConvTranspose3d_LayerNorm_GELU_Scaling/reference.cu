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

__global__ void convolution_kernel(
    const float* x,
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 18432;
    int i = (blockIdx.x % 18432) * blockDim.x + threadIdx.x;
    x += instance * 294912;
    conv_transpose_weight += instance * 131072;
    conv_transpose_bias += instance * 64;
    convolution_out += instance * 4718592;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{12, 12, 32}, {24, 24, 64}, {4, 4, 4}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                32, 64, 1, true);
}

__global__ void layer_norm_kernel(
    const float* layer_norm_weight,
    const float* layer_norm_bias,
    const float* convolution_out,
    float* layer_norm_out) {
    int64_t instance = blockIdx.x / 18432;
    int i = (blockIdx.x % 18432) * blockDim.x + threadIdx.x;
    layer_norm_weight += instance * 64;
    layer_norm_bias += instance * 64;
    convolution_out += instance * 4718592;
    layer_norm_out += instance * 4718592;

    layer_norm_out[i] = normalize(convolution_out + i / 64 * 64, 64, i % 64, 1e-05f) * layer_norm_weight[i % 64] + layer_norm_bias[i % 64];
}

__global__ void gelu_kernel(const float* layer_norm_out, float* gelu_out) {
    int64_t instance = blockIdx.x / 18432;
    int i = (blockIdx.x % 18432) * blockDim.x + threadIdx.x;
    layer_norm_out += instance * 4718592;
    gelu_out += instance * 4718592;

    gelu_out[i] = gelu(layer_norm_out[i]);
}

__global__ void output_kernel(const float* gelu_out, float* out) {
    int64_t instance = blockIdx.x / 18432;
    int i = (blockIdx.x % 18432) * blockDim.x + threadIdx.x;
    gelu_out += instance * 4718592;
    out += instance * 4718592;

    out[i] = gelu_out[i] * 1.0f;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 4718592 ||
        inputs[0].count != 294912 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 64 ||
        inputs[3].count != 64 ||
        inputs[4].count != 64) return;
    const float* x = inputs[0].fp32();  // [2, 32, 12, 12, 32]
    const float* conv_transpose_weight = inputs[1].fp32();  // [32, 64, 4, 4, 4]
    const float* conv_transpose_bias = inputs[2].fp32();  // [64]
    const float* layer_norm_weight = inputs[3].fp32();  // [64]
    const float* layer_norm_bias = inputs[4].fp32();  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 14155776 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<18432 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // native_layer_norm
    float* layer_norm_out = scratch + 4718592LL * instances;
    layer_norm_kernel<<<18432 * instances, 256, 0, stream>>>(
        layer_norm_weight, layer_norm_bias, convolution_out, layer_norm_out);

    // gelu
    float* gelu_out = scratch + 9437184LL * instances;
    gelu_kernel<<<18432 * instances, 256, 0, stream>>>(layer_norm_out, gelu_out);

    // mul
    float* out = output.fp32();
    output_kernel<<<18432 * instances, 256, 0, stream>>>(gelu_out, out);
    cudaFreeAsync(scratch, stream);
}
