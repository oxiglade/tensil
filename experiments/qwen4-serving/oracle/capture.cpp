#include "llama.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifdef NDEBUG
#error This capture requires assertions
#endif

// llama.cpp otherwise faults in every sparse page on CPU-only Linux hosts.
extern "C" void * mmap(void * addr, size_t size, int prot, int flags, int fd, off_t offset) noexcept {
    return reinterpret_cast<void *>(syscall(SYS_mmap, addr, size, prot, flags & ~MAP_POPULATE, fd, offset));
}

struct Capture {
    std::string phase;
    int tokens;
    int layers = 0;
    int rows = 0;
};

bool capture(ggml_tensor * t, bool ask, void * data) {
    auto & c = *static_cast<Capture *>(data);
    bool ple = t->op == GGML_OP_GET_ROWS && !strcmp(t->src[0]->name, "per_layer_token_embd.weight");
    if (ask) {
        return ple || (c.layers < 4 && t->name == "l_last-" + std::to_string(c.layers));
    }
    if (ple) {
        auto ids = static_cast<const int32_t *>(t->src[1]->data);
        auto table = static_cast<const char *>(t->src[0]->data);
        for (int i = 0; i < ggml_nelements(t->src[1]); ++i) {
            const char zero[72] = {};
            assert(memcmp(table + 72LL * ids[i], zero, 72) != 0);
            ++c.rows;
        }
        return true;
    }
    assert(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
    assert(t->ne[0] == 2048 && t->ne[1] == 4 && t->ne[2] == c.tokens && t->ne[3] == 1);
    auto values = static_cast<const float *>(t->data);
    for (int i = 0; i < ggml_nelements(t); ++i) {
        assert(std::isfinite(values[i]));
    }
    std::ofstream out(c.phase + "-" + std::to_string(c.layers++) + ".f32", std::ios::binary);
    out.write(static_cast<const char *>(t->data), ggml_nbytes(t));
    out.close();
    assert(out);
    return true;
}

int main(int argc, char ** argv) {
    assert(argc >= 2);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    auto model = llama_model_load_from_file(argv[1], mp);
    assert(model);
    Capture c;
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 8;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
#ifdef F32_ORACLE
    cp.type_k = cp.type_v = GGML_TYPE_F32;
#endif
    if (argc == 2) {
        cp.cb_eval = capture;
        cp.cb_eval_user_data = &c;
    }
    auto ctx = llama_init_from_model(model, cp);
    assert(ctx);
    auto batch = llama_batch_ext_init(ctx);
    llama_pos pos = 0;
    auto run = [&](const char * phase, std::initializer_list<llama_token> ids) {
        c = {phase, int(ids.size())};
        llama_batch_ext_clear(batch);
        for (auto id : ids) {
            int idx = llama_batch_ext_add_token(batch, 0, id);
            assert(idx >= 0);
            assert(llama_batch_ext_set_pos(batch, idx, &pos));
            if (argc > 2 && pos >= argc - 3) assert(llama_batch_ext_set_output_logits(batch, idx, true));
            ++pos;
        }
        assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
        llama_synchronize(ctx);
        assert(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == pos - 1);
        if (argc == 2) assert(c.layers == 4 && c.rows == c.tokens * 16);
    };
    if (argc == 2) {
        run("prefill", {1, 42, 314, 2718});
        run("cached", {17});
    } else {
        auto vocab = llama_model_get_vocab(model);
        const int n = llama_vocab_n_tokens(vocab);
        for (int i = 2; i < argc; ++i) run("prompt", {std::stoi(argv[i])});
        for (int step = 0; step < 8; ++step) {
            auto logits = llama_get_logits_ith(ctx, -1);
            assert(logits);
            std::ofstream out("logits-" + std::to_string(step) + ".f32", std::ios::binary);
            out.write(reinterpret_cast<const char *>(logits), n * sizeof(float));
            out.close();
            assert(out);
            llama_token id = std::max_element(logits, logits + n) - logits;
            printf("step=%d id=%d\n", step, id);
            fflush(stdout);
            if (llama_vocab_is_eog(vocab, id) || step == 7) break;
            run("decode", {id});
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
