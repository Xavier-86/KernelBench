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

__device__ float softplus(float x) { return x > 20 ? x : log1pf(expf(x)); }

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

__global__ void sub_kernel(const float* convolution_out, float* sub_out) {
    int64_t instance = blockIdx.x / 100;
    int i = (blockIdx.x % 100) * blockDim.x + threadIdx.x;
    convolution_out += instance * 25600;
    sub_out += instance * 25600;

    sub_out[i] = convolution_out[i] - 0.5f;
}

__global__ void hardswish_kernel(const float* sub_out, float* hardswish_out) {
    int64_t instance = blockIdx.x / 100;
    int i = (blockIdx.x % 100) * blockDim.x + threadIdx.x;
    sub_out += instance * 25600;
    hardswish_out += instance * 25600;

    hardswish_out[i] = sub_out[i] * fminf(1.f, fmaxf(0.f, (sub_out[i] + 3.f) / 6.f));
}

__global__ void max_pool2d_kernel(const float* hardswish_out, float* max_pool2d_out) {
    int64_t instance = blockIdx.x / 25;
    int i = (blockIdx.x % 25) * blockDim.x + threadIdx.x;
    hardswish_out += instance * 25600;
    max_pool2d_out += instance * 6400;

    max_pool2d_out[i] = pool(i, hardswish_out, Window{{1, 10, 10}, {1, 5, 5}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
}

__global__ void output_kernel(const float* max_pool2d_out, float* out) {
    int64_t instance = blockIdx.x / 25;
    int i = (blockIdx.x % 25) * blockDim.x + threadIdx.x;
    max_pool2d_out += instance * 6400;
    out += instance * 6400;

    out[i] = max_pool2d_out[i] * tanhf(softplus(max_pool2d_out[i]));
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 6400 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128) return;
    const float* x = inputs[0].fp32();  // [2, 64, 12, 12]
    const float* conv_weight = inputs[1].fp32();  // [128, 64, 3, 3]
    const float* conv_bias = inputs[2].fp32();  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 83200 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<100 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // sub
    float* sub_out = scratch + 25600LL * instances;
    sub_kernel<<<100 * instances, 256, 0, stream>>>(convolution_out, sub_out);

    // hardswish
    float* hardswish_out = scratch + 51200LL * instances;
    hardswish_kernel<<<100 * instances, 256, 0, stream>>>(sub_out, hardswish_out);

    // max_pool2d_with_indices
    float* max_pool2d_out = scratch + 76800LL * instances;
    max_pool2d_kernel<<<25 * instances, 256, 0, stream>>>(hardswish_out, max_pool2d_out);

    // mish
    float* out = output.fp32();
    output_kernel<<<25 * instances, 256, 0, stream>>>(max_pool2d_out, out);
    cudaFreeAsync(scratch, stream);
}
