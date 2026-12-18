// Minimal stock llama.cpp one-way (causal) option-code probability evaluator.
// Uses stock libllama.so llama_decode() on exact pre-tokenized prompt IDs and reads
// llama_get_logits_ith(ctx, -1) over the requested option code token IDs.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static void usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s --model <gguf> --in <prompts.txt> --out <probs.txt> "
        "[--threads N] [--n-ctx N] [--n-batch N]\n", prog);
}

int main(int argc, char ** argv) {
    std::string model_path, in_path, out_path;
    int threads = 8;
    int n_ctx = 4096;
    int n_batch = 2048;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!std::strcmp(argv[i], "--in") && i + 1 < argc) in_path = argv[++i];
        else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--n-ctx") && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--n-batch") && i + 1 < argc) n_batch = std::atoi(argv[++i]);
        else { usage(argv[0]); return 2; }
    }
    if (model_path.empty() || in_path.empty() || out_path.empty()) {
        usage(argv[0]);
        return 2;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;  // pure CPU stock llama.cpp path
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "error: failed to load model %s\n", model_path.c_str());
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_batch;
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "error: failed to init context\n");
        llama_model_free(model);
        return 1;
    }

    std::ifstream fin(in_path);
    std::ofstream fout(out_path);
    if (!fin || !fout) {
        std::fprintf(stderr, "error: failed to open input/output files\n");
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    fout << std::setprecision(10);

    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::string line;
    int done = 0;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        int idx = 0, n_tok = 0;
        iss >> idx >> n_tok;
        std::vector<llama_token> toks(n_tok);
        for (int i = 0; i < n_tok; ++i) iss >> toks[i];
        int n_codes = 0;
        iss >> n_codes;
        std::vector<int> codes(n_codes);
        for (int i = 0; i < n_codes; ++i) iss >> codes[i];

        llama_memory_clear(llama_get_memory(ctx), true);
        for (int pos = 0; pos < n_tok; pos += n_batch) {
            int cur = std::min(n_batch, n_tok - pos);
            batch.n_tokens = cur;
            for (int k = 0; k < cur; ++k) {
                batch.token[k] = toks[pos + k];
                batch.pos[k] = pos + k;
                batch.n_seq_id[k] = 1;
                batch.seq_id[k][0] = 0;
                batch.logits[k] = (pos + k == n_tok - 1) ? 1 : 0;
            }
            if (llama_decode(ctx, batch) != 0) {
                std::fprintf(stderr, "error: llama_decode failed at idx=%d pos=%d\n", idx, pos);
                return 1;
            }
        }

        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            std::fprintf(stderr, "error: null logits at idx=%d\n", idx);
            return 1;
        }
        std::vector<double> ls(n_codes);
        double m = -1e300;
        for (int i = 0; i < n_codes; ++i) {
            ls[i] = static_cast<double>(logits[codes[i]]);
            if (ls[i] > m) m = ls[i];
        }
        double s = 0.0;
        for (int i = 0; i < n_codes; ++i) {
            ls[i] = std::exp(ls[i] - m);
            s += ls[i];
        }
        fout << idx;
        for (int i = 0; i < n_codes; ++i) {
            fout << " " << (ls[i] / s);
        }
        fout << "\n";
        done++;
        if (done % 50 == 0) {
            std::fprintf(stderr, "  decoded %d prompts...\n", done);
        }
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
