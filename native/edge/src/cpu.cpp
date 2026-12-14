#include "cpu.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(GGML_BACKEND_DL)
#include <dlfcn.h>
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace edge {
namespace fs = std::filesystem;

void load_backends() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_log_set([](ggml_log_level level, const char *text, void *) {
            if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
        }, nullptr);
        const char *env = std::getenv("BASAL_EDGE_CPU_ISA");
        const std::string_view isa = env && *env ? env : "auto";
#ifdef GGML_BACKEND_DL
        // The executable may be a Python interpreter. Look next to libbasal_edge.
#ifdef _WIN32
        HMODULE module = nullptr;
        const DWORD flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        if (!GetModuleHandleExW(flags, reinterpret_cast<LPCWSTR>(&once), &module)) {
            throw std::runtime_error("cannot locate the edge runtime library");
        }
        std::wstring path(32768, L'\0');
        const DWORD length = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
        if (!length || length >= path.size()) throw std::runtime_error("cannot read the edge runtime library path");
        path.resize(length);
        const auto dir = fs::path(path).parent_path();
        const auto backend = [&](const std::string &name) { return dir / ("ggml-" + name + ".dll"); };
#else
        Dl_info info{};
        if (!dladdr(&once, &info) || !info.dli_fname) {
            throw std::runtime_error("cannot locate the edge runtime library");
        }
        const auto dir = fs::canonical(info.dli_fname).parent_path();
        const auto backend = [&](const std::string &name) { return dir / ("libggml-" + name + ".so"); };
#endif
        if (isa == "auto") {
            const auto utf8 = dir.u8string();
            ggml_backend_load_all_from_path(reinterpret_cast<const char *>(utf8.c_str()));
        } else {
            // ggml_backend_load also checks the variant's CPU feature score.
            const char *tag = isa == "avx2" ? "haswell" :
                               isa == "avx-vnni" ? "alderlake" :
                               isa == "avx512-vnni" ? "cascadelake" :
                               isa == "amx-int8" ? "sapphirerapids" : nullptr;
            // The individual-file loader takes a native narrow path, unlike load_all_from_path (UTF-8).
            if (!tag || !ggml_backend_load(backend(std::string("cpu-") + tag).string().c_str())) {
                throw std::runtime_error("unavailable BASAL_EDGE_CPU_ISA: " + std::string(isa));
            }
            for (auto name : {"cuda", "vulkan", "metal"}) {
                auto file = backend(name);
                if (fs::exists(file)) ggml_backend_load(file.string().c_str());
            }
        }
#else
        if (isa != "auto") throw std::runtime_error("BASAL_EDGE_CPU_ISA requires dynamic ggml CPU variants");
#endif
    });
}

namespace {

// Resolve through the selected variant. A dynamic build cannot link directly to ggml-cpu.
template <typename T>
T proc(ggml_backend_reg_t reg, const char *name) {
    auto address = ggml_backend_reg_get_proc_address(reg, name);
    if (!address) throw std::runtime_error(std::string("missing ggml CPU function: ") + name);
    return reinterpret_cast<T>(address);
}

std::string cpu_isa(ggml_backend_reg_t reg) {
    auto features = proc<ggml_backend_get_features_t>(reg, "ggml_backend_get_features")(reg);
    for (auto name : {"AMX_INT8", "AVX512_VNNI", "AVX512", "AVX_VNNI", "AVX2", "AVX", "NEON"}) {
        for (auto f = features; f->name; ++f) {
            if (std::string_view(f->name) == name) return name;
        }
    }
    return "generic";
}

#ifdef __linux__
// Respect the task's cpuset. Prefer a single NUMA node and use siblings only
// when the caller explicitly requests more workers than physical cores.
std::vector<int> placement(int requested) {
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return {};
    std::map<std::string, std::vector<int>> nodes;
    std::set<std::string> seen;
    std::vector<int> siblings;
    for (int id = 0; id < CPU_SETSIZE; ++id) {
        if (!CPU_ISSET(id, &allowed)) continue;
        const auto dir = fs::path("/sys/devices/system/cpu/cpu" + std::to_string(id));
        std::string core;
        if (std::ifstream(dir / "topology/thread_siblings_list") >> core && !seen.insert(core).second) {
            siblings.push_back(id);
            continue;
        }
        std::string node;
        std::error_code ec;
        for (const auto &entry : fs::directory_iterator(dir, ec)) {
            auto name = entry.path().filename().string();
            if (name.compare(0, 4, "node") == 0) {
                node = name;
                break;
            }
        }
        nodes[node].push_back(id);
    }
    std::vector<int> cpus;
    while (!nodes.empty()) {
        auto largest = std::max_element(nodes.begin(), nodes.end(), [](const auto &a, const auto &b) {
            return a.second.size() < b.second.size();
        });
        cpus.insert(cpus.end(), largest->second.begin(), largest->second.end());
        nodes.erase(largest);
    }
    if (requested) cpus.insert(cpus.end(), siblings.begin(), siblings.end());
    return cpus;
}
#elif defined(_WIN32)
// One variable-sized record per physical core, including all processor groups.
int physical_cores(int fallback) {
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (!bytes) return fallback;
    std::vector<unsigned char> data(bytes);
    using Record = PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<Record>(data.data()), &bytes)) {
        return fallback;
    }
    int count = 0;
    for (DWORD pos = 0; pos < bytes; ++count) {
        pos += reinterpret_cast<Record>(data.data() + pos)->Size;
    }
    return count ? count : fallback;
}
#endif

} // namespace

void CpuPool::attach(ggml_backend_t cpu, int requested_threads, bool host_gather) {
    if (!cpu || pool) throw std::runtime_error("cannot attach edge CPU thread pool");
    if (requested_threads < 0 || requested_threads > GGML_MAX_N_THREADS) {
        throw std::invalid_argument("invalid edge CPU thread count");
    }
    device = ggml_backend_get_device(cpu);
    auto reg = ggml_backend_dev_backend_reg(device);
    isa = cpu_isa(reg);
    const char *repack = std::getenv("BASAL_EDGE_REPACK");
    if (!host_gather && (!repack || std::string_view(repack) != "0")) {
        extra = proc<ggml_backend_dev_get_extra_bufts_t>(reg, "ggml_backend_dev_get_extra_bufts")(device);
    }

    int available = std::max(1u, std::thread::hardware_concurrency());
#ifdef __linux__
    auto cpus = placement(requested_threads);
    if (!cpus.empty()) available = static_cast<int>(cpus.size());
    if (host_gather) {
        // OpenMP workers may serve other libraries after this gather.
        // Only pin threads owned by the model's private pthread pool.
        auto features = proc<ggml_backend_get_features_t>(reg, "ggml_backend_get_features")(reg);
        for (auto f = features; f->name; ++f)
            if (std::string_view(f->name) == "OPENMP") cpus.clear();
    }
    if (const char *allocation = std::getenv("SLURM_CPUS_PER_TASK")) {
        long limit = std::strtol(allocation, nullptr, 10);
        if (limit > 0 && limit < available) available = static_cast<int>(limit);
    }
#elif defined(__APPLE__)
    if (!requested_threads) {
        size_t size = sizeof(available);
        sysctlbyname("hw.physicalcpu", &available, &size, nullptr, 0);
    }
#elif defined(_WIN32)
    if (!requested_threads) available = physical_cores(available);
#endif
    threads = std::min(requested_threads ? requested_threads : GGML_MAX_N_THREADS, available);
    // GPU gather is bandwidth-bound and separated by long GPU calls.
    // Avoid waking a full server or spinning between transfers.
    if (host_gather && !requested_threads) threads = std::min(threads, 8);
    auto params = ggml_threadpool_params_default(threads);
    if (host_gather) params.poll = 0;
#ifdef __linux__
    if (!cpus.empty()) {
        // ggml's pthread pool assigns the last set bit to the caller.
        int last = *std::max_element(cpus.begin(), cpus.begin() + threads);
        if (last < GGML_MAX_N_THREADS) {
            for (int i = 0; i < threads; ++i) params.cpumask[cpus[i]] = true;
            params.strict_cpu = true;
            caller_cpu = last;
        }
    }
#endif
    auto create = proc<decltype(&ggml_threadpool_new)>(reg, "ggml_threadpool_new");
    release = proc<decltype(&ggml_threadpool_free)>(reg, "ggml_threadpool_free");
    auto attach_pool = proc<decltype(&ggml_backend_cpu_set_threadpool)>(reg, "ggml_backend_cpu_set_threadpool");
    proc<ggml_backend_set_n_threads_t>(reg, "ggml_backend_set_n_threads")(cpu, threads);
    CpuAffinity guard(*this);
    pool = create(&params);
    if (!pool) throw std::runtime_error("ggml CPU thread pool allocation failed");
    attach_pool(cpu, pool);
}

ggml_backend_buffer_type_t CpuPool::packed_type(const ggml_tensor *weight) const {
    if (!extra || !*extra || !ggml_is_quantized(weight->type) || ggml_n_dims(weight) != 2) return nullptr;
    // Let ggml check the exact matrix dimensions and quantization for AMX /
    // CPU_REPACK. The probe has tensor metadata only, with no weight copy.
    ggml_context_ptr ctx(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
    if (!ctx) throw std::bad_alloc();
    auto probe = *weight;
    auto input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, probe.ne[0], 32);
    auto op = ggml_mul_mat(ctx.get(), &probe, input);
    for (auto p = extra; *p; ++p) {
        // The pinned AMX kernel accumulates into stale output on full tiles
        // with a single 32-element quantization block (see the tiny fixture).
        if (weight->ne[0] == 32 && std::string_view(ggml_backend_buft_name(*p)) == "AMX") continue;
        ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(*p, 0));
        probe.buffer = buffer.get();
        if (buffer && ggml_backend_dev_supports_op(device, op)) return *p;
    }
    return nullptr;
}

CpuPool::~CpuPool() {
    if (pool) release(pool);
}

CpuAffinity::CpuAffinity(const CpuPool &cpu) {
#ifdef __linux__
    if (cpu.caller_cpu >= 0 && sched_getaffinity(0, sizeof(saved), &saved) == 0) {
        restore = true;
        if (cpu.pool && CPU_ISSET(cpu.caller_cpu, &saved)) {
            cpu_set_t target;
            CPU_ZERO(&target);
            CPU_SET(cpu.caller_cpu, &target);
            sched_setaffinity(0, sizeof(target), &target);
        }
    }
#else
    (void) cpu;
#endif
}

CpuAffinity::~CpuAffinity() {
#ifdef __linux__
    if (restore) sched_setaffinity(0, sizeof(saved), &saved);
#endif
}

} // namespace edge
