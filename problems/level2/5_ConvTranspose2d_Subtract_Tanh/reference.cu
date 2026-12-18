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
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 313;
    int i = (blockIdx.x % 313) * blockDim.x + threadIdx.x;
    if (i >= 80000) return;
    x += instance * 18432;
    conv_transpose_weight += instance * 65536;
    conv_transpose_bias += instance * 64;
    convolution_out += instance * 80000;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{1, 12, 12}, {1, 25, 25}, {1, 4, 4}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                64, 64, 1, true);
}

__global__ void sub_kernel(const float* bias, const float* convolution_out, float* sub_out) {
    int64_t instance = blockIdx.x / 313;
    int i = (blockIdx.x % 313) * blockDim.x + threadIdx.x;
    if (i >= 80000) return;
    bias += instance * 64;
    convolution_out += instance * 80000;
    sub_out += instance * 80000;

    sub_out[i] = convolution_out[i] - bias[i / 625 % 64];
}

__global__ void output_kernel(const float* sub_out, float* out) {
    int64_t instance = blockIdx.x / 313;
    int i = (blockIdx.x % 313) * blockDim.x + threadIdx.x;
    if (i >= 80000) return;
    sub_out += instance * 80000;
    out += instance * 80000;

    out[i] = tanhf(sub_out[i]);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 80000 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 64 ||
        inputs[2].count != 65536 ||
        inputs[3].count != 64) return;
    const float* x = inputs[0].fp32();  // [2, 64, 12, 12]
    const float* bias = inputs[1].fp32();  // [64, 1, 1]
    const float* conv_transpose_weight = inputs[2].fp32();  // [64, 64, 4, 4]
    const float* conv_transpose_bias = inputs[3].fp32();  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 160000 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<313 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // sub
    float* sub_out = scratch + 80000LL * instances;
    sub_kernel<<<313 * instances, 256, 0, stream>>>(bias, convolution_out, sub_out);

    // tanh
    float* out = output.fp32();
    output_kernel<<<313 * instances, 256, 0, stream>>>(sub_out, out);
    cudaFreeAsync(scratch, stream);
}
