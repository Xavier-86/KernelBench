#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

// nvcc runs in a private directory. Publish only successful builds, using
// the library inode to detect interrupted or concurrent cache replacements.
class Compilation {
public:
    Compilation(const std::filesystem::path& source, const std::string& arch) : source_(source) {
        if (!std::filesystem::is_regular_file(source)) throw std::runtime_error("Missing source " + source.string());
        const std::filesystem::path root(KERNELFORGE_ROOT);
        cache_ = std::filesystem::path(KERNELFORGE_BUILD) / "kernels" / arch / source.lexically_relative(root);
        std::vector<std::string> args = {KERNELFORGE_NVCC, "-std=c++17", "-O3", "--threads=4", "--extended-lambda",
            "-ccbin", KERNELFORGE_HOST_COMPILER, "-shared", "--cudart=shared", "-Xcompiler=-fPIC", "-arch=" + arch,
            "-I", (root / "include").string(), source.string()};
        std::ostringstream key;
        for (const auto& arg : args) key << std::quoted(arg);
        for (auto name : {"CPATH", "CPLUS_INCLUDE_PATH", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"}) {
            const char* value = std::getenv(name);
            key << std::quoted(value ? value : "");
        }
        key_ = key.str();
        if (!valid()) start(args);
    }

    Compilation(const Compilation&) = delete;
    Compilation& operator=(const Compilation&) = delete;
    ~Compilation() {
        if (child_ > 0) wait();
        if (!work_.empty()) {
            std::error_code error;
            std::filesystem::remove_all(work_, error);
        }
    }

    std::filesystem::path finish() {
        if (work_.empty()) return cache_ / "kernel.so";
        if (child_ <= 0 || !wait()) throw std::runtime_error("nvcc failed for " + source_.string());
        const auto binary = work_ / "kernel.so";
        if (!write_manifest(binary)) return binary;
        std::filesystem::rename(binary, cache_ / "kernel.so");
        std::filesystem::rename(work_ / "manifest", cache_ / "manifest");
        return cache_ / "kernel.so";
    }

private:
    static std::string stamp(const struct stat& info, timespec time) {
        return std::to_string(info.st_ino) + "/" + std::to_string(info.st_size) + "/" +
               std::to_string(time.tv_sec) + "/" + std::to_string(time.tv_nsec);
    }

    bool valid() const {
        std::ifstream manifest(cache_ / "manifest");
        std::string key, recorded, file;
        struct stat binary{};
        // Publishing by rename changes ctime. Use mtime for the library and
        // ctime for sources, so restoring the mtime of an edited header is safe.
        if (!std::getline(manifest, key) || key != key_ || !(manifest >> recorded) ||
            stat((cache_ / "kernel.so").c_str(), &binary) ||
            stamp(binary, binary.st_mtim) != recorded) return false;
        while (manifest >> recorded) {
            if (recorded == "end") return true;
            struct stat info{};
            if (!(manifest >> std::quoted(file)) || stat(file.c_str(), &info) || stamp(info, info.st_ctim) != recorded)
                return false;
        }
        return false;
    }

    bool write_manifest(const std::filesystem::path& binary) const {
        struct stat info{};
        if (stat(binary.c_str(), &info)) return false;
        std::ofstream out(work_ / "manifest");
        out << key_ << '\n' << stamp(info, info.st_mtim) << '\n';
        auto record = [&](const std::string& file) {
            if (stat(file.c_str(), &info) || info.st_ctim.tv_sec > started_.tv_sec ||
                (info.st_ctim.tv_sec == started_.tv_sec && info.st_ctim.tv_nsec >= started_.tv_nsec))
                return false;
            out << stamp(info, info.st_ctim) << ' ' << std::quoted(file) << '\n';
            return true;
        };
        if (!record(KERNELFORGE_NVCC) || !record(KERNELFORGE_HOST_COMPILER) || !record(source_.string()))
            return false;
        // nvcc writes one dependency per continued line. Skip caching when a
        // dependency cannot be resolved, so a build can never use a partial list.
        std::ifstream deps(work_ / "kernel.d");
        std::string line;
        if (!std::getline(deps, line) || line.rfind("kernel :", 0) != 0) return false;
        line.erase(0, 8);
        for (;;) {
            const bool more = !line.empty() && line.back() == '\\';
            if (more) line.pop_back();
            line.erase(0, line.find_first_not_of(" \t"));
            line.erase(line.find_last_not_of(" \t") + 1);
            // Make-style dependencies escape spaces in project paths.
            for (size_t pos = 0; (pos = line.find("\\ ", pos)) != std::string::npos; ++pos)
                line.erase(pos, 1);
            if (!record(line)) return false;
            if (!more) break;
            if (!std::getline(deps, line)) return false;
        }
        out << "end\n";
        out.close();
        return bool(out);
    }

    void start(std::vector<std::string>& args) {
        std::filesystem::create_directories(cache_);
        auto temp = (cache_ / "job-XXXXXX").string();
        if (!mkdtemp(temp.data())) throw std::runtime_error("Cannot create a build directory");
        work_ = temp;
        clock_gettime(CLOCK_REALTIME, &started_);
        args.insert(args.end(), {"-MD", "-MF", (work_ / "kernel.d").string(),
                                 "-MT", "kernel", "-o", (work_ / "kernel.so").string()});
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);
        int error = posix_spawn(&child_, argv[0], nullptr, nullptr, argv.data(), environ);
        if (error) {
            std::filesystem::remove_all(work_);
            throw std::runtime_error("Cannot start nvcc: " + std::string(std::strerror(error)));
        }
    }

    bool wait() {
        int status = 0;
        pid_t result;
        do {
            result = waitpid(child_, &status, 0);
        } while (result < 0 && errno == EINTR);
        child_ = -1;
        return result > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }

    std::filesystem::path source_, cache_, work_;
    std::string key_;
    timespec started_{};
    pid_t child_ = -1;
};
