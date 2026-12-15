# KernelForge

**270 CUDA C++ problems · 572 test cases · One local GPU**

Write a kernel, check its output, and compare its runtime with a bundled CUDA implementation. Start with an elementwise operation and work up to convolution fusion, recurrent networks, and attention. The problems include local inputs, weights, and expected outputs so you can practice offline. The test cases are designed for GPUs with 16 GB of VRAM.

## 🚀 Quick start

Build from the repository root on Linux x86-64. You need an NVIDIA GPU and driver, the CUDA Toolkit with `nvcc`, a C++17 compiler compatible with your CUDA Toolkit, CMake 3.18 or newer, and zlib development headers.

```bash
cmake -S . -B build
cmake --build build && ./build/kernelforge doctor
```

`doctor` compiles the ReLU reference and runs six checks. You should see six lines ending in `PASS`.

### Optional CMake preset

With CMake 3.20 or newer, run `cmake --preset default` to configure `build/` using the shared preset in [CMakePresets.json](CMakePresets.json). CMake selects the compiler as usual.

## 🧭 Choose a problem

| Level | Count | Practice |
| --- | ---: | --- |
| [1 · Operators](problems/level1) | 100 | Thread indexing, reductions, shared memory |
| [2 · Fusion](problems/level2) | 100 | Combine operations and reduce intermediate writes |
| [3 · Models and blocks](problems/level3/README.md) | 50 | Residual paths, recurrent state, attention |
| [4 · Language models](problems/level4/README.md) | 20 | Token embeddings, attention masks, vocabulary projections |

Levels 3 and 4 use compact architectures and synthetic weights. The upstream model names and sizes identify the source workloads. Run `show` to see the local shapes, layer sequence, and parameter order. Benchmark results describe these practice configurations.

```bash
./build/kernelforge list
./build/kernelforge show 3/35
./build/kernelforge check 3/35 --answer
./build/kernelforge bench 4/7 --answer
```

## 🛠️ Write your first kernel

Create a solution for Level 1, problem 19. Running `init` again preserves your work.

```bash
./build/kernelforge show 1/19
./build/kernelforge init 1/19
```

Open `solutions/level1/19_ReLU/solution.cu`. ReLU maps `[-2, 0, 3]` to `[0, 0, 3]`. Assign one element to each thread and guard the last partial block. With 256 threads per block and 257 elements, only one thread in the second block should write.

```cpp
#include "problem.cuh"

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
./build/kernelforge check 1/19
./build/kernelforge bench 1/19
```

Try changing `block_size` to 128 and repeat the benchmark. Add `--answer` to either command to run the bundled [reference.cu](problems/level1/19_ReLU/reference.cu) directly.

### Tensor interface

The [problem header](include/problem.cuh) defines the host-side descriptors. Each tensor stores `instances` contiguous copies of its shape. `count` is the element count **per instance**. Launch on the supplied stream and write all `output.count * output.instances` elements. The runner also checks that inputs and weights retain their original values.

Run `./build/kernelforge show 3/1` to see the instance counts and estimated memory for `check` and `bench`. For instance `b`, each tensor starts at element offset `b * tensor.count`. The [batch helpers](include/batch.cuh) handle these offsets for you. See the [batched matrix multiplication example](problems/level1/3_Batched_matrix_multiplication/reference.cu).

Each problem folder contains a statement, `inputs.txt` with the argument order, `reference.cu`, and `cases.bin.gz` with the test data. Your code lives under `solutions/`. The [C++ runner](kernelforge.cpp) compiles kernels with `nvcc` and caches them in `build/kernels/`. Editing a source file or one of its included headers triggers recompilation on the next run.

## 📊 Interpret the results

**Correctness.** Eight problems use three shapes each. The other 262 use one shape each. Every shape has two fixed cases. Large tensors reuse tiles of values to limit storage. For the [251 batched problems](problems/batches.tsv), consecutive instances alternate between the two sets of inputs and weights. The two cases start with different seeds. The runner compares ReLU and integer results exactly. For other floating-point outputs it accepts an absolute error up to `1e-4 + 1e-4 × abs(expected)`.

**Check size.** `check`, `doctor`, and `verify-all` keep both seeds and all small edge cases. To shorten the feedback loop, they use about 1/16 of the repeated instances or rows in large cases. They check every output element and every input byte at that size. Use `bench` to catch bugs that only appear at full size.

**Performance.** `bench` checks every case at full size, then times the last case. It runs 10 warmups and records 100 CUDA Event intervals. The median describes a typical run. P95 shows the time at the 95th percentile. Speedup equals the reference median divided by your median. A result of `1.25x` means your kernel took 80% of the reference time.

### Verify all problems

Run these commands from the repository root to compile and check all 270 bundled CUDA references.

```bash
cmake --build build && ./build/kernelforge verify-all
```

The first run compiles multiple references in parallel. Later runs reuse cached kernels. While the GPU checks one problem, the CPU prepares upcoming problems. The runner uploads each problem’s seeds asynchronously and reuses GPU memory between cases.

In a terminal, the progress bar advances after each problem. Redirect standard output to keep the per-case results in a log. A successful run ends with `270/270 problems passed`.

## License

Copyright (c) 2027 XuMingyuan, 
Southeast University, Nanjing, China

KernelForge is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). The test data and problem statements are adapted from [KernelBench](https://github.com/ScalingIntelligence/KernelBench). The upstream MIT copyright and permission notice is in [NOTICE](NOTICE).
