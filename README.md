# CUDA Lab

**270 CUDA C++ exercises · 572 test cases · One local GPU**

Write a kernel, check its output, and compare its runtime with a bundled CUDA implementation. Start with an elementwise operation and work up to convolution fusion, recurrent networks, and attention. The exercises include local inputs, weights, and expected outputs so you can practice offline.

## 🚀 Quick start

Build from the repository root on Linux x86-64. You need an NVIDIA GPU and driver, the CUDA Toolkit with `nvcc`, a compatible C++17 compiler, CMake 3.18+, and zlib development headers. The example uses GCC 12 with CUDA 12.8.

```bash
cmake -S . -B build -DCMAKE_CXX_COMPILER=/usr/bin/g++-12
cmake --build build --parallel
./build/cuda-lab doctor
```

`doctor` compiles the ReLU reference and runs six checks. You should see six lines ending in `PASS`.

## 🧭 Choose an exercise

| Level | Count | Practice |
| --- | ---: | --- |
| [1 · Operators](exercises/level1) | 100 | Thread indexing, reductions, shared memory |
| [2 · Fusion](exercises/level2) | 100 | Combine operations and reduce intermediate writes |
| [3 · Models and blocks](exercises/level3/README.md) | 50 | Residual paths, recurrent state, attention |
| [4 · Language models](exercises/level4/README.md) | 20 | Token embeddings, attention masks, vocabulary projections |

Levels 3 and 4 use compact architectures and synthetic weights. The upstream model names and sizes identify the source workloads. Run `show` to see the local shapes, layer sequence, and parameter order. Benchmark results describe these practice configurations.

```bash
./build/cuda-lab list
./build/cuda-lab show 3/35
./build/cuda-lab check 3/35 --answer
./build/cuda-lab bench 4/7 --answer
```

## 🛠️ Write your first kernel

Create a solution for Level 1, exercise 19. Running `init` again preserves your work.

```bash
./build/cuda-lab show 1/19
./build/cuda-lab init 1/19
```

Open `solutions/level1/19_ReLU/solution.cu`. ReLU maps `[-2, 0, 3]` to `[0, 0, 3]`. Assign one element to each thread and guard the last partial block. With 256 threads per block and 257 elements, only one thread in the second block should write.

```cpp
#include "exercise.cuh"

__global__ void relu_kernel(const float* x, float* out, int64_t size) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] <= 0.0f ? 0.0f : x[idx];
    }
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count == 0) return;
    constexpr int block_size = 256;
    const int num_blocks = (output.count + block_size - 1) / block_size;
    relu_kernel<<<num_blocks, block_size, 0, stream>>>(
        inputs[0].fp32(), output.fp32(), output.count);
}
```

```bash
./build/cuda-lab check 1/19
./build/cuda-lab bench 1/19
```

Try changing `block_size` to 128 and repeat the benchmark. Add `--answer` to either command to run the bundled [reference.cu](exercises/level1/19_ReLU/reference.cu) directly.

### Tensor interface

The [exercise header](include/exercise.cuh) defines the host-side descriptors. Their data pointers refer to contiguous device memory. Read the dimensions and pointers on the host, launch on the supplied stream, and write all `output.count` elements. The runner also checks that inputs and weights retain their original values.

Each exercise folder contains a statement, `inputs.txt` with the argument order, `reference.cu`, and `cases.bin.gz` with the test data. Your code lives under `solutions/`. The [C++ runner](cuda_lab.cpp) compiles it with `nvcc` when you run a check or benchmark.

## 📊 Interpret the results

**Correctness.** Eight exercises use three shapes each. The other 262 use one practice shape each. Every shape has two fixed cases. Large fixtures reuse tiles of values to limit storage. The runner compares ReLU and integer results exactly. For other floating-point outputs it accepts an absolute error up to `1e-4 + 1e-4 × abs(expected)`.

**Performance.** After checking correctness, `bench` times the last case. It runs 10 warmups and records 100 CUDA Event intervals. The median describes a typical run. P95 shows the time at the 95th percentile. Speedup equals the reference median divided by your median. A result of `1.25x` means your kernel took 80% of the reference time.

To compile and check all 270 bundled CUDA references, run

```bash
./build/cuda-lab verify-all
```

## License

Copyright (c) 2027 XuMingyuan

CUDA Lab is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). Exercise data and problem statements are adapted from [KernelBench](https://github.com/ScalingIntelligence/KernelBench). The upstream MIT copyright and permission notice is in [NOTICE](NOTICE).
