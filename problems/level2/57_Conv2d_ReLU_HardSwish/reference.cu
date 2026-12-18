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

__global__ void convolution_kernel(
    const float* x,
    const float* conv_weight,
    const float* conv_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 50;
    int i = (blockIdx.x % 50) * blockDim.x + threadIdx.x;
    x += instance * 2304;
    conv_weight += instance * 4608;
    conv_bias += instance * 64;
    convolution_out += instance * 12800;

    convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                8, 64, 1, false);
}

__global__ void relu_kernel(const float* convolution_out, float* relu_out) {
    int64_t instance = blockIdx.x / 50;
    int i = (blockIdx.x % 50) * blockDim.x + threadIdx.x;
    convolution_out += instance * 12800;
    relu_out += instance * 12800;

    relu_out[i] = fmaxf(0.f, convolution_out[i]);
}

__global__ void add_kernel(const float* relu_out, float* add_out) {
    int64_t instance = blockIdx.x / 50;
    int i = (blockIdx.x % 50) * blockDim.x + threadIdx.x;
    relu_out += instance * 12800;
    add_out += instance * 12800;

    add_out[i] = relu_out[i] + 3.0f;
}

__global__ void div_kernel(const float* add_out, float* div_out) {
    int64_t instance = blockIdx.x / 50;
    int i = (blockIdx.x % 50) * blockDim.x + threadIdx.x;
    add_out += instance * 12800;
    div_out += instance * 12800;

    div_out[i] = add_out[i] / 6.0f;
}

__global__ void clamp_kernel(const float* div_out, float* clamp_out) {
    int64_t instance = blockIdx.x / 50;
    int i = (blockIdx.x % 50) * blockDim.x + threadIdx.x;
    div_out += instance * 12800;
    clamp_out += instance * 12800;

    clamp_out[i] = fminf(1.0f, fmaxf(0.0f, div_out[i]));
}

__global__ void output_kernel(const float* relu_out, const float* clamp_out, float* out) {
    int64_t instance = blockIdx.x / 50;
    int i = (blockIdx.x % 50) * blockDim.x + threadIdx.x;
    relu_out += instance * 12800;
    clamp_out += instance * 12800;
    out += instance * 12800;

    out[i] = relu_out[i] * clamp_out[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 12800 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 4608 ||
        inputs[2].count != 64) return;
    const float* x = inputs[0].fp32();  // [2, 8, 12, 12]
    const float* conv_weight = inputs[1].fp32();  // [64, 8, 3, 3]
    const float* conv_bias = inputs[2].fp32();  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 64000 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<50 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // relu
    float* relu_out = scratch + 12800LL * instances;
    relu_kernel<<<50 * instances, 256, 0, stream>>>(convolution_out, relu_out);

    // add
    float* add_out = scratch + 25600LL * instances;
    add_kernel<<<50 * instances, 256, 0, stream>>>(relu_out, add_out);

    // div
    float* div_out = scratch + 38400LL * instances;
    div_kernel<<<50 * instances, 256, 0, stream>>>(add_out, div_out);

    // clamp
    float* clamp_out = scratch + 51200LL * instances;
    clamp_kernel<<<50 * instances, 256, 0, stream>>>(div_out, clamp_out);

    // mul
    float* out = output.fp32();
    output_kernel<<<50 * instances, 256, 0, stream>>>(relu_out, clamp_out, out);
    cudaFreeAsync(scratch, stream);
}
