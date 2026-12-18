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

__global__ void softplus_kernel(const float* convolution_out, float* softplus_out) {
    int64_t instance = blockIdx.x / 100;
    int i = (blockIdx.x % 100) * blockDim.x + threadIdx.x;
    convolution_out += instance * 25600;
    softplus_out += instance * 25600;

    softplus_out[i] = softplus(convolution_out[i]);
}

__global__ void tanh_kernel(const float* softplus_out, float* tanh_out) {
    int64_t instance = blockIdx.x / 100;
    int i = (blockIdx.x % 100) * blockDim.x + threadIdx.x;
    softplus_out += instance * 25600;
    tanh_out += instance * 25600;

    tanh_out[i] = tanhf(softplus_out[i]);
}

__global__ void mul_kernel(const float* convolution_out, const float* tanh_out, float* mul_out) {
    int64_t instance = blockIdx.x / 100;
    int i = (blockIdx.x % 100) * blockDim.x + threadIdx.x;
    convolution_out += instance * 25600;
    tanh_out += instance * 25600;
    mul_out += instance * 25600;

    mul_out[i] = tanh_out[i] * convolution_out[i];
}

__global__ void output_kernel(
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    const float* mul_out,
    float* out) {
    int64_t instance = blockIdx.x / 100;
    int i = (blockIdx.x % 100) * blockDim.x + threadIdx.x;
    bn_weight += instance * 128;
    bn_bias += instance * 128;
    bn_running_mean += instance * 128;
    bn_running_var += instance * 128;
    mul_out += instance * 25600;
    out += instance * 25600;

    int c = i / 100 % 128;
    out[i] = (mul_out[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 25600 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128 ||
        inputs[3].count != 128 ||
        inputs[4].count != 128 ||
        inputs[5].count != 128 ||
        inputs[6].count != 128 ||
        inputs[7].count != 1) return;
    const float* x = inputs[0].fp32();  // [2, 64, 12, 12]
    const float* conv_weight = inputs[1].fp32();  // [128, 64, 3, 3]
    const float* conv_bias = inputs[2].fp32();  // [128]
    const float* bn_weight = inputs[3].fp32();  // [128]
    const float* bn_bias = inputs[4].fp32();  // [128]
    const float* bn_running_mean = inputs[5].fp32();  // [128]
    const float* bn_running_var = inputs[6].fp32();  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 102400 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<100 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // softplus
    float* softplus_out = scratch + 25600LL * instances;
    softplus_kernel<<<100 * instances, 256, 0, stream>>>(convolution_out, softplus_out);

    // tanh
    float* tanh_out = scratch + 51200LL * instances;
    tanh_kernel<<<100 * instances, 256, 0, stream>>>(softplus_out, tanh_out);

    // mul
    float* mul_out = scratch + 76800LL * instances;
    mul_kernel<<<100 * instances, 256, 0, stream>>>(convolution_out, tanh_out, mul_out);

    // Batch normalization with supplied statistics
    float* out = output.fp32();
    output_kernel<<<100 * instances, 256, 0, stream>>>(
        bn_weight, bn_bias, bn_running_mean, bn_running_var, mul_out, out);
    cudaFreeAsync(scratch, stream);
}
