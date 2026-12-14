#include "exercise.cuh"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <zlib.h>

namespace fs = std::filesystem;
const fs::path root = CUDA_LAB_ROOT;

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Exercise {
    std::string id;
    fs::path fixture;
    fs::path reference;
    fs::path solution;
    fs::path description;
    std::vector<std::string> input_names;
};

std::vector<Exercise> exercises() {
    std::map<std::pair<int, int>, Exercise> entries;
    for (int level : {1, 2, 3, 4}) {
        std::string name = "level" + std::to_string(level);
        for (const auto& entry : fs::directory_iterator(root / "exercises" / name)) {
            if (!entry.is_directory()) continue;
            auto folder = entry.path();
            std::string stem = folder.filename();
            int number = std::stoi(stem);
            std::string id = std::to_string(level) + "/" + std::to_string(number);
            std::ifstream manifest(folder / "inputs.txt");
            if (!manifest) throw std::runtime_error("Cannot read inputs for " + id);
            Exercise exercise{id, folder / "cases.bin.gz", folder / "reference.cu",
                root / "solutions" / name / stem / "solution.cu", folder / "README.md", {}};
            std::string input;
            while (std::getline(manifest, input)) exercise.input_names.push_back(input);
            entries[{level, number}] = std::move(exercise);
        }
    }
    std::vector<Exercise> result;
    for (auto& entry : entries) result.push_back(std::move(entry.second));
    return result;
}

class Fixture {
public:
    explicit Fixture(const fs::path& path) : file_(gzopen(path.c_str(), "rb"), gzclose) {
        if (!file_) throw std::runtime_error("Cannot open " + path.string());
        char magic[5];
        read(magic, sizeof(magic));
        if (std::memcmp(magic, "CLAB1", sizeof(magic)) != 0)
            throw std::runtime_error("Unrecognized fixture format");
    }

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
};

enum DType : uint8_t { Float32, Int64, Bool };

struct HostTensor {
    Tensor descriptor{};
    DType dtype;
    uint8_t rank;
    std::vector<uint8_t> data;

    explicit HostTensor(Fixture& fixture) {
        dtype = fixture.read<DType>();
        rank = fixture.read<uint8_t>();
        if (rank > 8 || dtype > Bool) throw std::runtime_error("Invalid tensor descriptor");
        descriptor.count = 1;
        for (int axis = 0; axis < rank; ++axis) {
            int64_t dimension = fixture.read<int64_t>();
            if (dimension <= 0 || dimension > (1LL << 28) / descriptor.count)
                throw std::runtime_error("Invalid tensor dimension");
            descriptor.shape[axis] = dimension;
            descriptor.count *= dimension;
        }
        data.resize(descriptor.count * (dtype == Float32 ? 4 : dtype == Int64 ? 8 : 1));
        fixture.read(data.data(), data.size());
    }
};

struct TestCase {
    uint32_t seed;
    std::vector<HostTensor> inputs;
    HostTensor expected;

    explicit TestCase(Fixture& fixture)
        : seed(fixture.read<uint32_t>()), inputs(read_inputs(fixture)), expected(fixture) {}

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

class DeviceTensor {
public:
    explicit DeviceTensor(const HostTensor& host) : descriptor(host.descriptor) {
        void* data = nullptr;
        check_cuda(cudaMalloc(&data, host.data.size()));
        storage_.reset(data);
        descriptor.data = data;
    }

    Tensor descriptor;

private:
    std::unique_ptr<void, DeviceDeleter> storage_;
};

class BuildDirectory {
public:
    BuildDirectory() {
        std::string name = (fs::temp_directory_path() / "cuda-lab-XXXXXX").string();
        if (!mkdtemp(name.data())) throw std::runtime_error("Cannot create a build directory");
        path = name;
    }

    ~BuildDirectory() {
        std::error_code error;
        fs::remove_all(path, error);
    }

    fs::path path;
};

void compile(const fs::path& source, const fs::path& output) {
    if (!fs::is_regular_file(source)) throw std::runtime_error("Missing source " + source.string());
    int device = 0;
    cudaDeviceProp props{};
    check_cuda(cudaGetDevice(&device));
    check_cuda(cudaGetDeviceProperties(&props, device));
    std::string arch = "-arch=sm_" + std::to_string(props.major) + std::to_string(props.minor);
    std::vector<std::string> args = {CUDA_LAB_NVCC, "-std=c++17", "-O3", "--extended-lambda",
        "-ccbin", CUDA_LAB_HOST_COMPILER, "-shared", "-Xcompiler=-fPIC", arch,
        "-I", (root / "include").string(), source.string(), "-o", output.string()};
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    pid_t child = fork();
    if (child < 0) throw std::runtime_error("Cannot start nvcc");
    if (child == 0) {
        execv(argv[0], argv.data());
        _exit(127);
    }
    int status = 0;
    pid_t result;
    do {
        result = waitpid(child, &status, 0);
    } while (result < 0 && errno == EINTR);
    if (result < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error("nvcc failed for " + source.string());
}

struct LibraryDeleter {
    void operator()(void* handle) const { dlclose(handle); }
};

class Kernel {
public:
    explicit Kernel(const fs::path& source) {
        auto library = build_.path / "kernel.so";
        compile(source, library);
        handle_.reset(dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL));
        if (!handle_) throw std::runtime_error(dlerror());
        function = reinterpret_cast<decltype(function)>(dlsym(handle_.get(), "solve"));
        if (!function) throw std::runtime_error("The shared library does not export solve");
    }

    void (*function)(const Tensor*, Tensor, cudaStream_t);

private:
    BuildDirectory build_;
    std::unique_ptr<void, LibraryDeleter> handle_;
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

template<class T>
T load(const std::vector<uint8_t>& data, size_t index) {
    T value;
    std::memcpy(&value, data.data() + index * sizeof(T), sizeof(T));
    return value;
}

void check_output(const HostTensor& expected, const std::vector<uint8_t>& actual, bool exact) {
    for (int64_t i = 0; i < expected.descriptor.count; ++i) {
        if (expected.dtype == Float32) {
            float want = load<float>(expected.data, i);
            float got = load<float>(actual, i);
            if (got == want || (!exact && std::isfinite(got) && std::isfinite(want) &&
                std::abs(got - want) <= 1e-4f + 1e-4f * std::abs(want))) continue;
            std::cerr << "Expected " << want << ", got " << got << '\n';
        } else if (expected.dtype == Int64) {
            if (load<int64_t>(expected.data, i) == load<int64_t>(actual, i)) continue;
        } else if (expected.data[i] == actual[i]) {
            continue;
        }
        throw std::runtime_error("Incorrect output at index " + std::to_string(i));
    }
}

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

void evaluate(const Exercise& exercise, bool use_reference, bool benchmark) {
    Kernel kernel(use_reference ? exercise.reference : exercise.solution);
    Fixture fixture(exercise.fixture);
    unsigned count = fixture.read<uint32_t>();
    if (count == 0 || count > 32) throw std::runtime_error("Invalid test count");
    Stream stream;
    for (unsigned test = 0; test < count; ++test) {
        TestCase data(fixture);
        std::vector<DeviceTensor> device_inputs;
        std::vector<Tensor> inputs;
        for (const auto& host : data.inputs) {
            auto& tensor = device_inputs.emplace_back(host).descriptor;
            check_cuda(cudaMemcpyAsync(tensor.data, host.data.data(), host.data.size(),
                                       cudaMemcpyHostToDevice, stream.handle));
            inputs.push_back(tensor);
        }
        DeviceTensor output(data.expected);
        auto size = data.expected.data.size();
        std::vector<uint8_t> actual(size);
        auto check = [&](const Kernel& candidate) {
            check_cuda(cudaMemsetAsync(output.descriptor.data, 0xff, size, stream.handle));
            candidate.function(inputs.data(), output.descriptor, stream.handle);
            check_cuda(cudaGetLastError());
            check_cuda(cudaStreamSynchronize(stream.handle));
            check_cuda(cudaMemcpy(actual.data(), output.descriptor.data, size, cudaMemcpyDeviceToHost));
            check_output(data.expected, actual, exercise.id == "1/19");
            for (size_t i = 0; i < data.inputs.size(); ++i) {
                std::vector<uint8_t> bytes(data.inputs[i].data.size());
                check_cuda(cudaMemcpy(bytes.data(), inputs[i].data, bytes.size(), cudaMemcpyDeviceToHost));
                if (bytes != data.inputs[i].data) throw std::runtime_error("Input or parameter modified");
            }
        };
        check(kernel);
        std::cout << exercise.id << " seed=" << data.seed << " PASS\n";
        if (benchmark && test + 1 == count) {
            auto [median, p95] = measure(kernel, inputs, output.descriptor, stream.handle);
            std::cout << std::fixed << std::setprecision(6)
                      << "CUDA median " << median << " ms, P95 " << p95 << " ms\n";
            if (!use_reference) {
                Kernel reference(exercise.reference);
                check(reference);
                auto [baseline, ignored] = measure(reference, inputs, output.descriptor, stream.handle);
                std::cout << "CUDA reference median " << baseline << " ms, speedup "
                          << baseline / median << "x\n";
            }
        }
    }
}

void describe(const Exercise& exercise) {
    Fixture fixture(exercise.fixture);
    unsigned count = fixture.read<uint32_t>();
    std::cout << exercise.id << ' ' << exercise.fixture.parent_path().filename().string() << '\n'
              << "Reference " << exercise.reference << '\n';
    std::ifstream description(exercise.description);
    if (!description) throw std::runtime_error("Cannot read " + exercise.description.string());
    std::cout << description.rdbuf() << '\n';
    auto print = [](const HostTensor& tensor) {
        const char* types[] = {"float32", "int64", "bool"};
        std::cout << types[tensor.dtype] << " [";
        for (int axis = 0; axis < tensor.rank; ++axis)
            std::cout << (axis ? ", " : "") << tensor.descriptor.shape[axis];
        std::cout << "]\n";
    };
    for (unsigned test = 0; test < count; ++test) {
        TestCase data(fixture);
        std::cout << "Case " << test + 1 << " (seed " << data.seed << ")\n";
        for (size_t i = 0; i < data.inputs.size(); ++i) {
            std::cout << "  inputs[" << i << "] ";
            if (i < exercise.input_names.size()) std::cout << exercise.input_names[i] << ' ';
            print(data.inputs[i]);
        }
        std::cout << "  output ";
        print(data.expected);
    }
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help") {
            std::cout << "Usage: cuda-lab list | doctor | verify-all\n"
                      << "       cuda-lab show|init|check|bench LEVEL/NUMBER [--answer]\n";
            return argc < 2;
        }
        std::string command = argv[1];
        auto tasks = exercises();
        if (command == "list" && argc == 2) {
            for (const auto& task : tasks)
                std::cout << task.id << ' ' << task.fixture.parent_path().filename().string() << '\n';
            return 0;
        }
        if (command == "verify-all" && argc == 2) {
            size_t passed = 0;
            for (const auto& task : tasks) {
                try {
                    evaluate(task, true, false);
                    ++passed;
                } catch (const std::exception& error) {
                    std::cerr << task.id << " FAIL " << error.what() << '\n';
                }
            }
            std::cout << passed << '/' << tasks.size() << " exercises passed\n";
            return passed != tasks.size() || tasks.size() != 270;
        }
        if (command == "doctor" && argc == 2) {
            auto task = std::find_if(tasks.begin(), tasks.end(), [](const auto& task) {
                return task.id == "1/19";
            });
            if (task == tasks.end()) throw std::runtime_error("Missing ReLU exercise");
            evaluate(*task, true, false);
            return 0;
        }
        bool use_reference = argc == 4 && std::string(argv[3]) == "--answer";
        if ((argc != 3 && !use_reference) ||
            (use_reference && command != "check" && command != "bench"))
            throw std::runtime_error("See cuda-lab --help");
        auto task = std::find_if(tasks.begin(), tasks.end(), [&](const auto& task) {
            return task.id == argv[2];
        });
        if (task == tasks.end()) throw std::runtime_error("Unknown exercise");
        if (command == "show") {
            describe(*task);
        } else if (command == "init") {
            fs::create_directories(task->solution.parent_path());
            if (!fs::exists(task->solution)) {
                std::ofstream file(task->solution);
                file << "#include \"exercise.cuh\"\n\n"
                        "void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {\n"
                        "    // TODO: Launch a CUDA kernel and write the result to output.data.\n"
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
