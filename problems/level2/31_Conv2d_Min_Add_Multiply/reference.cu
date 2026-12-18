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
    int64_t instance = blockIdx.x / 100;
    int i = (blockIdx.x % 100) * blockDim.x + threadIdx.x;
    x += instance * 18432;
    conv_weight += instance * 73728;
    conv_bias += instance * 128;
    convolution_out += instance * 25600;

    convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                64, 128, 1, false);
}

__global__ void minimum_kernel(const float* convolution_out, float* minimum_out) {
    int64_t instance = blockIdx.x / 100;
    int i = (blockIdx.x % 100) * blockDim.x + threadIdx.x;
    convolution_out += instance * 25600;
    minimum_out += instance * 25600;

    minimum_out[i] = fminf(convolution_out[i], 0.5f);
}

__global__ void add_kernel(const float* bias, const float* minimum_out, float* add_out) {
    int64_t instance = blockIdx.x / 100;
    int i = (blockIdx.x % 100) * blockDim.x + threadIdx.x;
    bias += instance * 128;
    minimum_out += instance * 25600;
    add_out += instance * 25600;

    add_out[i] = minimum_out[i] + bias[i / 100 % 128];
}

__global__ void output_kernel(const float* add_out, float* out) {
    int64_t instance = blockIdx.x / 100;
    int i = (blockIdx.x % 100) * blockDim.x + threadIdx.x;
    add_out += instance * 25600;
    out += instance * 25600;

    out[i] = add_out[i] * 2.0f;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 25600 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 128 ||
        inputs[2].count != 73728 ||
        inputs[3].count != 128) return;
    const float* x = inputs[0].fp32();  // [2, 64, 12, 12]
    const float* bias = inputs[1].fp32();  // [128, 1, 1]
    const float* conv_weight = inputs[2].fp32();  // [128, 64, 3, 3]
    const float* conv_bias = inputs[3].fp32();  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 76800 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<100 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // minimum
    float* minimum_out = scratch + 25600LL * instances;
    minimum_kernel<<<100 * instances, 256, 0, stream>>>(convolution_out, minimum_out);

    // add
    float* add_out = scratch + 51200LL * instances;
    add_kernel<<<100 * instances, 256, 0, stream>>>(bias, minimum_out, add_out);

    // mul
    float* out = output.fp32();
    output_kernel<<<100 * instances, 256, 0, stream>>>(add_out, out);
    cudaFreeAsync(scratch, stream);
}
