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

__global__ void convolution_kernel(
    const float* x,
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 4096;
    int i = (blockIdx.x % 4096) * blockDim.x + threadIdx.x;
    x += instance * 221184;
    conv_transpose_weight += instance * 1024000;
    conv_transpose_bias += instance * 128;
    convolution_out += instance * 1048576;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{12, 12, 12}, {16, 16, 16}, {5, 5, 5}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                64, 128, 1, true);
}

__global__ void mul_kernel(const float* convolution_out, float* mul_out) {
    int64_t instance = blockIdx.x / 4096;
    int i = (blockIdx.x % 4096) * blockDim.x + threadIdx.x;
    convolution_out += instance * 1048576;
    mul_out += instance * 1048576;

    mul_out[i] = convolution_out[i] * 2.0f;
}

__global__ void batch_norm_kernel(
    const float* batch_norm_weight,
    const float* batch_norm_bias,
    const float* batch_norm_running_mean,
    const float* batch_norm_running_var,
    const float* mul_out,
    float* batch_norm_out) {
    int64_t instance = blockIdx.x / 4096;
    int i = (blockIdx.x % 4096) * blockDim.x + threadIdx.x;
    batch_norm_weight += instance * 128;
    batch_norm_bias += instance * 128;
    batch_norm_running_mean += instance * 128;
    batch_norm_running_var += instance * 128;
    mul_out += instance * 1048576;
    batch_norm_out += instance * 1048576;

    int c = i / 4096 % 128;
    batch_norm_out[i] = (mul_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
}

__global__ void output_kernel(const float* batch_norm_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    batch_norm_out += instance * 1048576;
    out += instance * 256;

    out[i] = reduce_mean(batch_norm_out + i / 1 * 4096 + i % 1, 4096, 1);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 256 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 1024000 ||
        inputs[2].count != 128 ||
        inputs[3].count != 128 ||
        inputs[4].count != 128 ||
        inputs[5].count != 128 ||
        inputs[6].count != 128 ||
        inputs[7].count != 1) return;
    const float* x = inputs[0].fp32();  // [2, 64, 12, 12, 12]
    const float* conv_transpose_weight = inputs[1].fp32();  // [64, 128, 5, 5, 5]
    const float* conv_transpose_bias = inputs[2].fp32();  // [128]
    const float* batch_norm_weight = inputs[3].fp32();  // [128]
    const float* batch_norm_bias = inputs[4].fp32();  // [128]
    const float* batch_norm_running_mean = inputs[5].fp32();  // [128]
    const float* batch_norm_running_var = inputs[6].fp32();  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 3145728 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<4096 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // mul
    float* mul_out = scratch + 1048576LL * instances;
    mul_kernel<<<4096 * instances, 256, 0, stream>>>(convolution_out, mul_out);

    // Batch normalization with supplied statistics
    float* batch_norm_out = scratch + 2097152LL * instances;
    batch_norm_kernel<<<4096 * instances, 256, 0, stream>>>(
        batch_norm_weight, batch_norm_bias, batch_norm_running_mean, batch_norm_running_var, mul_out, batch_norm_out);

    // mean
    float* out = output.fp32();
    output_kernel<<<instances, 256, 0, stream>>>(batch_norm_out, out);
    cudaFreeAsync(scratch, stream);
}
