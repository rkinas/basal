#pragma once

#include "ggml-backend.h"

#include <string>

#ifdef __linux__
#include <sched.h>
#endif

namespace edge {

void load_backends();

struct CpuPool {
    CpuPool() = default;
    CpuPool(const CpuPool &) = delete;
    CpuPool &operator=(const CpuPool &) = delete;
    ~CpuPool();

    void attach(ggml_backend_t cpu, int requested_threads, bool host_gather = false);
    ggml_backend_buffer_type_t packed_type(const ggml_tensor *weight) const;

    int threads = 0;
    std::string isa;

private:
    friend struct CpuAffinity;
#ifdef __linux__
    int caller_cpu = -1;
#endif
    ggml_backend_dev_t device = nullptr;
    ggml_backend_buffer_type_t *extra = nullptr;
    ggml_threadpool_t pool = nullptr;
    void (*release)(ggml_threadpool_t) = nullptr;
};

// ggml uses the calling thread as worker zero. Scope its pin to the current call.
struct CpuAffinity {
    explicit CpuAffinity(const CpuPool &cpu);
    CpuAffinity(const CpuAffinity &) = delete;
    CpuAffinity &operator=(const CpuAffinity &) = delete;
    ~CpuAffinity();

private:
#ifdef __linux__
    cpu_set_t saved;
    bool restore = false;
#endif
};

} // namespace edge
