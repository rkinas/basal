#include "model.h"

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>

namespace edge {

namespace {
constexpr size_t page = 4096;
size_t aligned(size_t bytes) { return (bytes + page - 1) / page * page; }

auto inputs(const Graph &g) {
    return std::array<Tensor, 9>{g.embeddings, g.ple, g.read, g.pos[0], g.pos[1],
                                 g.mask[0][0], g.mask[0][1], g.mask[1][0], g.mask[1][1]};
}
} // namespace

bool VulkanInputs::strix(ggml_backend_t gpu) {
    // The device name alone cannot distinguish the 16, 32 and 40 CU chips.
    // Ask the active Vulkan plugin for the same check it uses to select tiles.
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(gpu));
    auto is_8060s = reinterpret_cast<bool (*)(ggml_backend_t)>(
        ggml_backend_reg_get_proc_address(reg, "basal_edge_vk_is_8060s"));
    return is_8060s && is_8060s(gpu);
}

void VulkanInputs::Release::operator()(char *ptr) const {
    ::operator delete(ptr, std::align_val_t(page));
}

bool VulkanInputs::reserve(ggml_backend_t gpu, const Graph &worst, size_t available) {
    // A pack needs up to three more readout indices than a solo prompt.
    size_t bytes = 0;
    for (auto t : inputs(worst)) {
        if (t) bytes += aligned(ggml_nbytes(t) + (t == worst.read ? 3 * sizeof(int32_t) : 0));
    }
    if (bytes > available || bytes > ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(gpu)))
        return false;
    memory.reset(static_cast<char *>(::operator new(bytes, std::align_val_t(page), std::nothrow)));
    if (!memory) return false;
    // Pinned ggml-vulkan implements the import hook on RADV even though it
    // does not advertise arbitrary mmap support. It checks extension, pointer
    // alignment, and HOST_VISIBLE | HOST_COHERENT | HOST_CACHED at import.
    buffer.reset(ggml_backend_dev_buffer_from_host_ptr(ggml_backend_get_device(gpu), memory.get(), bytes, bytes));
    if (!buffer) memory.reset();
    else capacity = worst.length;
    return bool(buffer);
}

int VulkanInputs::plan_batches(ggml_backend_t gpu, const Weights &w, ggml_gallocr_t alloc,
                               size_t budget, Graph &worst, size_t &scratch) const {
    // Independent attention lanes can fragment the arena differently. Check
    // the largest permitted bucket for each width before reserving scratch.
    int limit = 1;
    for (int rows = 2; rows <= 4; ++rows) {
        const int length = std::min(capacity, max_prompt) / rows / 32 * 32;
        if (length < 64) break;
        Graph pack(w, gpu, length, rows);
        bind(pack);
        size_t bytes = 0;
        ggml_gallocr_reserve_n_size(alloc, pack.graph, nullptr, nullptr, &bytes);
        if (bytes > budget) break;
        if (bytes > scratch) {
            worst = std::move(pack);
            scratch = bytes;
        }
        limit = rows;
    }
    return limit;
}

void VulkanInputs::bind(Graph &graph) const {
    size_t offset = 0;
    for (auto t : inputs(graph)) {
        if (!t) continue;
        auto base = static_cast<char *>(ggml_backend_buffer_get_base(buffer.get()));
        if (offset + ggml_nbytes(t) > size() ||
            ggml_backend_tensor_alloc(buffer.get(), t, base + offset) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("cannot bind Vulkan graph input");
        offset += aligned(ggml_nbytes(t));
    }
}

void *VulkanInputs::host(const ggml_tensor *t) const {
    auto base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buffer.get()));
    return memory.get() + (reinterpret_cast<uintptr_t>(t->data) - base);
}

void VulkanInputs::gather(const Weights &w, const Graph &g, const int32_t *tokens, const int32_t *lens, int offset) const {
    for (auto [src, dst] : {std::make_pair(w.tokens, g.embeddings), std::make_pair(w.per_layer, g.ple)}) {
        auto ids = tokens;
        const size_t stride = dst->nb[1];
        auto rows = static_cast<uint8_t *>(host(dst)) + offset * stride;
        for (int b = 0; b < g.batch; ++b) {
            w.host_gather->run(src, ids, lens[b], rows, dst->type != GGML_TYPE_F32);
            // Padded rows must decode to the same positive zero as a solo prompt.
            const size_t first = lens[b] * stride, end = g.length * stride;
            std::memset(rows + first, 0, end - first);
            if (dst->type == GGML_TYPE_Q6_K) {
                const size_t block = ggml_blck_size(dst->type);
                for (size_t i = first; i < end; i += ggml_type_size(dst->type))
                    std::memset(rows + i + block / 2, 0xaa, block / 4);
            }
            rows += end;
            ids += lens[b];
        }
    }
}

ggml_status VulkanInputs::compute(ggml_backend_t gpu, const Weights &w, const Graph &g,
                                  const int32_t *tokens, const int32_t *lens, int next) const {
    // GET_ROWS reads only the current indices. Fill the disjoint half of
    // both tables while the queue runs, and always drain before returning.
    struct Finish {
        ggml_backend_t gpu;
        ~Finish() { ggml_backend_synchronize(gpu); }
    } finish{gpu};
    auto status = ggml_backend_graph_compute_async(gpu, g.graph);
    if (status == GGML_STATUS_SUCCESS) gather(w, g, tokens, lens, next);
    return status;
}

} // namespace edge
