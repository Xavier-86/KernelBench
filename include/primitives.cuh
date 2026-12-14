#pragma once
#include "exercise.cuh"
#include <math_constants.h>

// Assign one output element to each thread.
template<class Function>
__global__ void map_kernel(int n, Function f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) f(i);
}

template<class Function>
void parallel_for(int count, cudaStream_t stream, Function f) {
    map_kernel<<<(count + 255) / 256, 256, 0, stream>>>(count, f);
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

__device__ float pool(int i, const float* x, Window window, bool average) {
    int base = i / window.output.size() * window.input.size();
    float value = average ? 0 : -CUDART_INF_F;
    for (int tap = 0; tap < window.kernel.size(); ++tap) {
        int pos = window.sample(i % window.output.size(), tap, false);
        if (pos >= 0)
            value = average ? value + x[base + pos] : fmaxf(value, x[base + pos]);
    }
    return average ? value / window.kernel.size() : value;
}

enum class Reduce { Sum, Mean, Min, Max, ArgMin, ArgMax, Norm, LogSumExp };

__device__ double reduce(const float* x, int count, int stride, Reduce op) {
    double value = 0;
    int best = 0;
    for (int j = 0; j < count; ++j) {
        float v = x[j * stride];
        if (op == Reduce::Norm) value += double(v) * v;
        else if (op == Reduce::Sum || op == Reduce::Mean) value += v;
        else {
            bool smaller = op == Reduce::Min || op == Reduce::ArgMin;
            if (!j || (smaller ? v < value : v > value)) {
                value = v;
                best = j;
            }
        }
    }
    if (op == Reduce::ArgMin || op == Reduce::ArgMax) return best;
    if (op == Reduce::Mean) return value / count;
    if (op == Reduce::Norm) return sqrt(value);
    if (op == Reduce::LogSumExp) {
        double sum = 0;
        for (int j = 0; j < count; ++j) sum += exp(x[j * stride] - value);
        return value + log(sum);
    }
    return value;
}

__device__ float normalize(const float* x, int count, int position, float eps) {
    double mean = reduce(x, count, 1, Reduce::Mean);
    double variance = 0;
    for (int j = 0; j < count; ++j) {
        double diff = x[j] - mean;
        variance += diff * diff;
    }
    return (x[position] - mean) / sqrt(variance / count + eps);
}

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float softplus(float x) { return x > 20 ? x : log1pf(expf(x)); }
__device__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678f)); }
