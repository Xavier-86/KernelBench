#include "problem.cuh"
#include "kernel_build.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include <zlib.h>

namespace fs = std::filesystem;
const fs::path root = KERNELFORGE_ROOT;

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Initialize CUDA only for commands that actually execute a kernel.
const std::string& gpu_arch() {
    static const std::string arch = [] {
        int device;
        cudaDeviceProp props{};
        check_cuda(cudaGetDevice(&device));
        check_cuda(cudaGetDeviceProperties(&props, device));
        // Retain freed blocks for subsequent seeds and problems. The pool grows
        // on demand and can release unused blocks under allocation pressure.
        cudaMemPool_t pool;
        check_cuda(cudaDeviceGetDefaultMemPool(&pool, device));
        uint64_t limit = 14ULL << 30;
        check_cuda(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &limit));
        return "sm_" + std::to_string(props.major) + std::to_string(props.minor);
    }();
    return arch;
}

struct Problem {
    std::string id;
    fs::path fixture;
    fs::path reference;
    fs::path solution;
    fs::path description;
    std::vector<std::string> input_names;
    int instances = 1;
    size_t scratch_bytes = 0;
};

std::vector<Problem> problems() {
    std::map<std::pair<int, int>, Problem> entries;
    for (int level : {1, 2, 3, 4}) {
        std::string name = "level" + std::to_string(level);
        for (const auto& entry : fs::directory_iterator(root / "problems" / name)) {
            if (!entry.is_directory()) continue;
            auto folder = entry.path();
            std::string stem = folder.filename();
            int number = std::stoi(stem);
            std::string id = std::to_string(level) + "/" + std::to_string(number);
            std::ifstream manifest(folder / "inputs.txt");
            if (!manifest) throw std::runtime_error("Cannot read inputs for " + id);
            Problem problem{id, folder / "cases.bin.gz", folder / "reference.cu",
                root / "solutions" / name / stem / "solution.cu", folder / "README.md", {}};
            std::string input;
            while (std::getline(manifest, input)) problem.input_names.push_back(input);
            entries[{level, number}] = std::move(problem);
        }
    }
    std::ifstream batches(root / "problems" / "batches.tsv");
    std::string header;
    if (!std::getline(batches, header) || header != "problem\tinstances\tscratch_bytes_per_instance")
        throw std::runtime_error("Missing or invalid problems/batches.tsv");
    std::string line;
    while (std::getline(batches, line)) {
        std::istringstream row(line);
        int level, number, instances;
        size_t scratch;
        char slash;
        if (!(row >> level >> slash >> number >> instances >> scratch) || slash != '/' ||
            instances < 2 || instances > (1 << 22) || scratch > (1ULL << 32) ||
            (instances > 65535 && instances % 32768 != 0))
            throw std::runtime_error("Invalid problem batch: " + line);
        auto entry = entries.find({level, number});
        if (entry == entries.end() || entry->second.instances != 1)
            throw std::runtime_error("Unknown or duplicate problem batch: " + line);
        auto& task = entry->second;
        task.instances = instances;
        task.scratch_bytes = scratch;
    }
    std::vector<Problem> result;
    for (auto& entry : entries) result.push_back(std::move(entry.second));
    return result;
}

class Fixture {
public:
    explicit Fixture(const fs::path& path) : file_(gzopen(path.c_str(), "rb"), gzclose) {
        if (!file_) throw std::runtime_error("Cannot open " + path.string());
        gzbuffer(file_.get(), 65536);
        char magic[5];
        read(magic, sizeof(magic));
        tiled_ = std::memcmp(magic, "CLAB2", sizeof(magic)) == 0;
        if (!tiled_ && std::memcmp(magic, "CLAB1", sizeof(magic)) != 0)
            throw std::runtime_error("Unrecognized fixture format");
    }

    bool stores_tiles() const { return tiled_; }

    void read(void* data, unsigned size) {
        if (gzread(file_.get(), data, size) != static_cast<int>(size))
            throw std::runtime_error("Truncated or corrupt fixture");
    }

    template<class T>
    T read() {
        T value;
        read(&value, sizeof(value));
        return value;
    }

private:
    std::unique_ptr<gzFile_s, decltype(&gzclose)> file_;
    bool tiled_ = false;
};

enum DType : uint8_t { Float32, Int64, Bool };

struct HostTensor {
    Tensor descriptor{};
    DType dtype;
    uint8_t rank;
    std::vector<uint8_t> data;
    size_t tile_offset = 0;

    explicit HostTensor(Fixture& fixture) {
        dtype = fixture.read<DType>();
        rank = fixture.read<uint8_t>();
        if (rank > 8 || dtype > Bool) throw std::runtime_error("Invalid tensor descriptor");
        const int64_t max_elements = fixture.stores_tiles() ? 1LL << 31 : 1LL << 28;
        descriptor.count = 1;
        for (int axis = 0; axis < rank; ++axis) {
            int64_t dimension = fixture.read<int64_t>();
            if (dimension <= 0 || dimension > max_elements / descriptor.count)
                throw std::runtime_error("Invalid tensor dimension");
            descriptor.shape[axis] = dimension;
            descriptor.count *= dimension;
        }
        // CLAB2 stores one tile per tensor. It repeats to fill the logical shape.
        const int64_t elements = fixture.stores_tiles() ? fixture.read<uint32_t>() : descriptor.count;
        if (elements <= 0 || elements > (1LL << 28) || descriptor.count % elements != 0)
            throw std::runtime_error("Invalid tensor tile size");
        data.resize(elements * element_size());
        fixture.read(data.data(), data.size());
        if (dtype == Float32 && is_tiled()) {
            for (size_t offset = 0; offset < data.size(); offset += sizeof(float)) {
                float value;
                std::memcpy(&value, data.data() + offset, sizeof(value));
                if (!std::isfinite(value)) throw std::runtime_error("Nonfinite value in tensor tile");
            }
        }
    }

    size_t element_size() const { return dtype == Float32 ? 4 : dtype == Int64 ? 8 : 1; }
    size_t byte_size() const { return descriptor.count * element_size() * descriptor.instances; }
    // A batched tile holds the two seeds in alternating order.
    size_t tile_bytes() const { return data.size() * (descriptor.instances > 1 ? 2 : 1); }
    bool is_tiled() const { return tile_bytes() != byte_size(); }

    void check_pair(const HostTensor& other) const {
        if (dtype != other.dtype || rank != other.rank || data.size() != other.data.size() ||
            !std::equal(descriptor.shape, descriptor.shape + rank, other.descriptor.shape))
            throw std::runtime_error("Mismatched tensor shapes in a batch");
    }
};

struct TestCase {
    uint32_t seed;
    std::vector<HostTensor> inputs;
    HostTensor expected;

    TestCase(Fixture& fixture, int instances)
        : seed(fixture.read<uint32_t>()), inputs(read_inputs(fixture)), expected(fixture) {
        for (auto& input : inputs) input.descriptor.instances = instances;
        expected.descriptor.instances = instances;
    }

    // Preserve both seeds, small edge cases and complete stored tiles.
    // The benchmark always validates and times the original descriptors.
    void reduce_for_check() {
        constexpr int divisor = 16;
        int instances = expected.descriptor.instances;
        if (instances > 1) {
            // Keep A/B/A whenever the original batch has at least three instances.
            instances = std::max(3, (instances + divisor - 1) / divisor);
            instances = std::min(instances, expected.descriptor.instances);
            if (instances > 65535) instances = instances / 32768 * 32768;
            for (auto& input : inputs) input.descriptor.instances = instances;
            expected.descriptor.instances = instances;
            return;
        }

        // Large tiled activations, normalizations and reductions have independent
        // leading rows. Leave matrices, convolutions and small edge cases intact.
        auto& input = inputs.front();
        if (!input.is_tiled() || !expected.is_tiled() || input.byte_size() < (2ULL << 30))
            return;
        const auto rows = expected.descriptor.shape[0];
        if (rows < divisor || input.descriptor.shape[0] != rows) return;
        const auto kept = (rows + divisor - 1) / divisor;
        for (auto* tensor : {&input, &expected}) {
            const auto count = tensor->descriptor.count / rows * kept;
            if (count * tensor->element_size() % tensor->data.size() != 0) return;
        }
        for (auto* tensor : {&input, &expected}) {
            tensor->descriptor.count = tensor->descriptor.count / rows * kept;
            tensor->descriptor.shape[0] = kept;
        }
    }

    void check_pair(const TestCase& other) const {
        if (inputs.size() != other.inputs.size()) throw std::runtime_error("Mismatched input counts");
        for (size_t i = 0; i < inputs.size(); ++i) inputs[i].check_pair(other.inputs[i]);
        expected.check_pair(other.expected);
    }

    size_t device_bytes(const Problem& problem) const {
        size_t bytes = problem.scratch_bytes * expected.descriptor.instances + expected.byte_size();
        for (const auto& input : inputs) bytes += input.byte_size();
        return bytes;
    }

    static std::vector<HostTensor> read_inputs(Fixture& fixture) {
        unsigned count = fixture.read<uint32_t>();
        if (count == 0 || count > 1024) throw std::runtime_error("Invalid input count");
        std::vector<HostTensor> inputs;
        for (unsigned i = 0; i < count; ++i) inputs.emplace_back(fixture);
        return inputs;
    }
};

struct DeviceDeleter {
    void operator()(void* data) const { cudaFree(data); }
};

struct StreamDeleter {
    cudaStream_t stream;
    void operator()(void* data) const { cudaFreeAsync(data, stream); }
};

struct LibraryDeleter {
    void operator()(void* handle) const { dlclose(handle); }
};

class Library {
public:
    explicit Library(Compilation& build) {
        handle_.reset(dlopen(build.finish().c_str(), RTLD_NOW | RTLD_LOCAL));
        if (!handle_) throw std::runtime_error(dlerror());
    }

    template<class Function>
    Function symbol(const char* name) const {
        auto address = dlsym(handle_.get(), name);
        if (!address) throw std::runtime_error(dlerror());
        return reinterpret_cast<Function>(address);
    }

private:
    std::unique_ptr<void, LibraryDeleter> handle_;
};

Compilation& verifier_build() {
    static Compilation build(root / "include" / "verify.cu", gpu_arch());
    return build;
}

Library& verifier() {
    static Library library(verifier_build());
    return library;
}

class DeviceTensor {
public:
    DeviceTensor(const HostTensor& host, cudaStream_t stream)
        : descriptor(host.descriptor), storage_(nullptr, StreamDeleter{stream}) {
        void* data = nullptr;
        check_cuda(cudaMallocAsync(&data, host.byte_size(), stream));
        storage_.reset(data);
        descriptor.data = data;
    }

    void upload(const HostTensor& host, const uint8_t* tiles, cudaStream_t stream) const {
        auto* device = static_cast<uint8_t*>(descriptor.data);
        if (host.is_tiled()) {
            using Expand = void (*)(void*, const void*, size_t, unsigned, cudaStream_t);
            static const auto expand = verifier().symbol<Expand>("expand");
            expand(device, tiles + host.tile_offset, host.byte_size(), host.tile_bytes(), stream);
            check_cuda(cudaGetLastError());
            return;
        }
        check_cuda(cudaMemcpyAsync(device, tiles + host.tile_offset, host.tile_bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
    }

    Tensor descriptor;

private:
    std::unique_ptr<void, StreamDeleter> storage_;
};

struct Kernel {
    Library library;
    decltype(&solve) function;

    explicit Kernel(Compilation& build)
        : library(build), function(library.symbol<decltype(&solve)>("solve")) {}
};

struct Stream {
    cudaStream_t handle;
    Stream() { check_cuda(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
};

struct Event {
    cudaEvent_t handle;
    Event() { check_cuda(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
};

struct PinnedDeleter {
    void operator()(void* data) const { cudaFreeHost(data); }
};

// Pack the compact tiles once. The transfer stream can upload later cases while
// the compute stream expands and checks the current case.
class VerificationData {
public:
    explicit VerificationData(std::vector<TestCase>& cases) : ready_(cases.size()) {
        size_t bytes = 0;
        size_t results = 0;
        auto place = [&](HostTensor& tensor) {
            tensor.tile_offset = bytes;
            bytes += (tensor.tile_bytes() + 15) & ~size_t{15};
        };
        for (auto& data : cases) {
            for (auto& input : data.inputs) place(input);
            place(data.expected);
            results = std::max(results, data.inputs.size() + 1);
        }
        void* memory = nullptr;
        if (pinned_bytes_ < bytes) {
            check_cuda(cudaMallocHost(&memory, bytes));
            pinned_.reset(memory);
            pinned_bytes_ = bytes;
        }
        check_cuda(cudaMalloc(&memory, bytes + results * sizeof(unsigned long long)));
        device_.reset(memory);
        errors_ = reinterpret_cast<unsigned long long*>(tiles() + bytes);
        auto* host = static_cast<uint8_t*>(pinned_.get());
        // Pack A/B and B/A directly into pinned memory, avoiding temporary copies.
        for (size_t i = 0; i < cases.size(); ++i) {
            const auto& data = cases[i];
            const bool paired = data.expected.descriptor.instances > 1;
            const auto& next = paired ? cases[1 - i] : data;
            auto pack = [&](const HostTensor& tensor, const HostTensor& other) {
                auto* dest = host + tensor.tile_offset;
                std::memcpy(dest, tensor.data.data(), tensor.data.size());
                if (paired) std::memcpy(dest + tensor.data.size(), other.data.data(), other.data.size());
            };
            for (size_t j = 0; j < data.inputs.size(); ++j) pack(data.inputs[j], next.inputs[j]);
            pack(data.expected, next.expected);
            size_t start = data.inputs.front().tile_offset;
            size_t end = data.expected.tile_offset + data.expected.tile_bytes();
            check_cuda(cudaMemcpyAsync(tiles() + start, host + start, end - start,
                                       cudaMemcpyHostToDevice, transfer_.handle));
            check_cuda(cudaEventRecord(ready_[i].handle, transfer_.handle));
        }
    }

    ~VerificationData() {
        // Drain outstanding copies even if compilation or a check failed.
        cudaStreamSynchronize(transfer_.handle);
    }

    uint8_t* tiles() const { return static_cast<uint8_t*>(device_.get()); }

    void wait(size_t test, cudaStream_t stream) const {
        check_cuda(cudaStreamWaitEvent(stream, ready_[test].handle, 0));
    }

    void verify(const TestCase& data, const std::vector<Tensor>& inputs, Tensor output,
                bool exact, cudaStream_t stream) const {
        using Compare = void (*)(const void*, const void*, size_t, unsigned, bool, bool,
                                 unsigned long long*, cudaStream_t);
        static auto compare = verifier().symbol<Compare>("compare");
        std::vector<unsigned long long> errors(inputs.size() + 1);
        const auto bytes = errors.size() * sizeof(errors[0]);
        check_cuda(cudaMemsetAsync(errors_, 0xff, bytes, stream));
        auto check = [&](const HostTensor& host, Tensor tensor, size_t slot) {
            compare(tensor.data, tiles() + host.tile_offset, host.byte_size(), host.tile_bytes(),
                    slot == 0 && host.dtype == Float32, slot != 0 || exact, errors_ + slot, stream);
            check_cuda(cudaGetLastError());
        };
        check(data.expected, output, 0);
        for (size_t i = 0; i < inputs.size(); ++i) check(data.inputs[i], inputs[i], i + 1);
        check_cuda(cudaMemcpyAsync(errors.data(), errors_, bytes, cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));
        if (errors[0] != ~0ULL) {
            size_t index = errors[0] / data.expected.element_size();
            throw std::runtime_error("Incorrect output at index " + std::to_string(index) +
                                     " (seed " + std::to_string(data.seed) + ")");
        }
        for (size_t i = 1; i < errors.size(); ++i) {
            if (errors[i] != ~0ULL)
                throw std::runtime_error("Input or parameter modified (seed " +
                                         std::to_string(data.seed) + ")");
        }
    }

private:
    // Only one problem uses the GPU at a time. Reuse the largest pinned
    // allocation instead of pinning and unpinning memory for every problem.
    inline static std::unique_ptr<void, PinnedDeleter> pinned_;
    inline static size_t pinned_bytes_ = 0;
    std::unique_ptr<void, DeviceDeleter> device_;
    unsigned long long* errors_;
    Stream transfer_;
    std::vector<Event> ready_;
};

std::pair<float, float> measure(const Kernel& kernel, const std::vector<Tensor>& inputs,
                               Tensor output, cudaStream_t stream) {
    for (int i = 0; i < 10; ++i) kernel.function(inputs.data(), output, stream);
    std::vector<Event> events(101);
    check_cuda(cudaEventRecord(events.front().handle, stream));
    for (size_t i = 1; i < events.size(); ++i) {
        kernel.function(inputs.data(), output, stream);
        check_cuda(cudaGetLastError());
        check_cuda(cudaEventRecord(events[i].handle, stream));
    }
    check_cuda(cudaEventSynchronize(events.back().handle));
    std::vector<float> times(100);
    for (size_t i = 0; i < times.size(); ++i)
        check_cuda(cudaEventElapsedTime(&times[i], events[i].handle, events[i + 1].handle));
    std::sort(times.begin(), times.end());
    return {(times[49] + times[50]) / 2, times[94]};
}

std::vector<TestCase> read_cases(const Problem& problem, bool benchmark) {
    Fixture fixture(problem.fixture);
    unsigned count = fixture.read<uint32_t>();
    if (count == 0 || count > 32) throw std::runtime_error("Invalid test count");
    std::vector<TestCase> cases;
    cases.reserve(count);
    for (unsigned i = 0; i < count; ++i) cases.emplace_back(fixture, problem.instances);
    if (!benchmark) {
        for (auto& data : cases) data.reduce_for_check();
    }
    if (problem.instances > 1) {
        // Each packed tile alternates the seeds. They must have matching layouts.
        if (count != 2) throw std::runtime_error("Batched problems require two seeds");
        cases[0].check_pair(cases[1]);
    }
    return cases;
}

// Skip thread creation for tiny fixtures. Keep all GPU calls
// on the main thread and wait for the CPU data only when the problem is due.
struct Pending {
    std::future<std::vector<TestCase>> cases;
    Compilation compilation;

    Pending(const Problem& problem, bool reference, bool benchmark)
        : cases(std::async(fs::file_size(problem.fixture) > (4 << 10)
                               ? std::launch::async : std::launch::deferred,
                           read_cases, std::cref(problem), benchmark)),
          compilation(reference ? problem.reference : problem.solution, gpu_arch()) {}
};

void evaluate(const Problem& problem, bool use_reference, bool benchmark,
              Pending* pending = nullptr, bool report_passes = true) {
    std::unique_ptr<Pending> local;
    if (!pending) {
        local = std::make_unique<Pending>(problem, use_reference, benchmark);
        pending = local.get();
    }
    // On a cold start, compile the verifier alongside the problem.
    verifier_build();
    // Initialize the CUDA stream while the CPU decompresses the fixture.
    Stream stream;
    auto cases = pending->cases.get();
    const auto count = cases.size();
    VerificationData verification(cases);
    // Register the upload and comparison kernels before loading the problem.
    // The first launch may already expand a batched input.
    verifier();
    Kernel kernel(pending->compilation);
    for (unsigned test = 0; test < count; ++test) {
        const auto& data = cases[test];
        verification.wait(test, stream.handle);
        std::vector<DeviceTensor> device_inputs;
        std::vector<Tensor> inputs;
        device_inputs.reserve(data.inputs.size());
        inputs.reserve(data.inputs.size());
        for (const auto& host : data.inputs) {
            const auto& input = device_inputs.emplace_back(host, stream.handle);
            input.upload(host, verification.tiles(), stream.handle);
            inputs.push_back(input.descriptor);
        }
        DeviceTensor output(data.expected, stream.handle);
        auto check = [&](const Kernel& candidate) {
            check_cuda(cudaMemsetAsync(output.descriptor.data, 0xff, data.expected.byte_size(), stream.handle));
            candidate.function(inputs.data(), output.descriptor, stream.handle);
            check_cuda(cudaGetLastError());
            verification.verify(data, inputs, output.descriptor, problem.id == "1/19", stream.handle);
        };
        check(kernel);
        if (report_passes) std::cout << problem.id << " seed=" << data.seed << " PASS\n";
        if (benchmark && test + 1 == count) {
            auto [median, p95] = measure(kernel, inputs, output.descriptor, stream.handle);
            std::cout << std::fixed << std::setprecision(6)
                      << "CUDA median " << median << " ms, P95 " << p95 << " ms\n";
            if (!use_reference) {
                Compilation reference_build(problem.reference, gpu_arch());
                Kernel reference(reference_build);
                check(reference);
                auto [baseline, ignored] = measure(reference, inputs, output.descriptor, stream.handle);
                std::cout << "CUDA reference median " << baseline << " ms, speedup "
                          << baseline / median << "x\n";
            }
        }
    }
}

void describe(const Problem& problem) {
    Fixture fixture(problem.fixture);
    unsigned count = fixture.read<uint32_t>();
    std::cout << problem.id << ' ' << problem.fixture.parent_path().filename().string() << '\n'
              << "Reference " << problem.reference << '\n';
    std::ifstream description(problem.description);
    if (!description) throw std::runtime_error("Cannot read " + problem.description.string());
    std::cout << description.rdbuf() << '\n';
    auto print = [](const HostTensor& tensor) {
        const char* types[] = {"float32", "int64", "bool"};
        std::cout << types[tensor.dtype] << " [";
        for (int axis = 0; axis < tensor.rank; ++axis)
            std::cout << (axis ? ", " : "") << tensor.descriptor.shape[axis];
        std::cout << "]\n";
    };
    for (unsigned test = 0; test < count; ++test) {
        TestCase data(fixture, problem.instances);
        std::cout << "Case " << test + 1 << " (seed " << data.seed << ")\n";
        auto describe_size = [&](const char* label) {
            int instances = data.expected.descriptor.instances;
            std::cout << "  " << label << " " << instances
                      << (instances == 1 ? " instance, " : " instances, ")
                      << (data.device_bytes(problem) + (1 << 20) - 1) / (1 << 20)
                      << " MiB including scratch\n";
        };
        describe_size("bench");
        for (size_t i = 0; i < data.inputs.size(); ++i) {
            std::cout << "  inputs[" << i << "] ";
            if (i < problem.input_names.size()) std::cout << problem.input_names[i] << ' ';
            print(data.inputs[i]);
        }
        std::cout << "  output ";
        print(data.expected);
        const auto rows = data.expected.descriptor.shape[0];
        data.reduce_for_check();
        describe_size("check");
        if (data.expected.descriptor.shape[0] != rows) {
            std::cout << "  check inputs[0] ";
            print(data.inputs.front());
            std::cout << "  check output ";
            print(data.expected);
        }
    }
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help") {
            std::cout << "Usage: kernelforge list | doctor | verify-all\n"
                      << "       kernelforge show|init|check|bench LEVEL/NUMBER [--answer]\n";
            return argc < 2;
        }
        std::string command = argv[1];
        auto tasks = problems();
        if (command == "list" && argc == 2) {
            for (const auto& task : tasks)
                std::cout << task.id << ' ' << task.fixture.parent_path().filename().string() << '\n';
            return 0;
        }
        if (command == "verify-all" && argc == 2) {
            const bool interactive = isatty(STDOUT_FILENO);
            const size_t total = tasks.size();
            size_t completed = 0;
            size_t passed = 0;
            auto draw_progress = [&] {
                constexpr size_t width = 24;
                const size_t filled = total == 0 ? 0 : completed * width / total;
                std::cout << "\rVerifying [" << std::string(filled, '#')
                          << std::string(width - filled, '-') << "] "
                          << std::setw(3) << completed << '/' << total
                          << "  Failed: " << completed - passed << std::flush;
            };
            if (interactive) draw_progress();
            // Keep a bounded number of nvcc processes ahead of the GPU. Only
            // the current problem loads its library and expands its tensors.
            const size_t window = std::clamp(std::thread::hardware_concurrency(), 1u, 24u);
            std::vector<std::unique_ptr<Pending>> pending(total);
            std::vector<std::string> failures(total);
            size_t next = 0;
            for (const auto& task : tasks) {
                while (next < total && next < completed + window) {
                    try {
                        pending[next] = std::make_unique<Pending>(tasks[next], true, false);
                    } catch (const std::exception& error) {
                        failures[next] = error.what();
                    }
                    ++next;
                }
                try {
                    if (!pending[completed]) throw std::runtime_error(failures[completed]);
                    evaluate(task, true, false, pending[completed].get(), !interactive);
                    ++passed;
                } catch (const std::exception& error) {
                    if (interactive) std::cout << '\n';
                    std::cerr << task.id << " FAIL " << error.what() << '\n';
                }
                pending[completed].reset();
                ++completed;
                if (interactive) draw_progress();
            }
            if (interactive) std::cout << '\n';
            std::cout << passed << '/' << total << " problems passed\n";
            return passed != total || total != 270;
        }
        if (command == "doctor" && argc == 2) {
            auto task = std::find_if(tasks.begin(), tasks.end(), [](const auto& task) {
                return task.id == "1/19";
            });
            if (task == tasks.end()) throw std::runtime_error("Missing ReLU problem");
            evaluate(*task, true, false);
            return 0;
        }
        bool use_reference = argc == 4 && std::string(argv[3]) == "--answer";
        if ((argc != 3 && !use_reference) ||
            (use_reference && command != "check" && command != "bench"))
            throw std::runtime_error("See kernelforge --help");
        auto task = std::find_if(tasks.begin(), tasks.end(), [&](const auto& task) {
            return task.id == argv[2];
        });
        if (task == tasks.end()) throw std::runtime_error("Unknown problem");
        if (command == "show") {
            describe(*task);
        } else if (command == "init") {
            fs::create_directories(task->solution.parent_path());
            if (!fs::exists(task->solution)) {
                std::ofstream file(task->solution);
                file << "#include \"problem.cuh\"\n\n"
                        "void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {\n"
                        "    // Write output.count elements for each of output.instances instances.\n"
                        "}\n";
                if (!file) throw std::runtime_error("Cannot create solution");
            }
            std::cout << task->solution << '\n';
        } else if (command == "check" || command == "bench") {
            evaluate(*task, use_reference, command == "bench");
        } else {
            throw std::runtime_error("Unknown command");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
