// exact.cpp: batch (row) invariance probe for llama.cpp.
//
// Teacher-forces N tokens of a text after a P-token prefix and compares, bit for bit:
//   (plain)  one token per llama_decode call (M=1), the reference
//   (block)  the same tokens as rows of an M-token llama_decode call, started from a state
//            that was restored from the plain run (so only the forward pass shape differs)
//   (drift)  the same, but the state is never restored (the state written by verify passes is kept,
//            as in speculative decoding when every draft is accepted)
// Also records the state bytes (full, and recurrent/partial only) after each block against plain.
// Mode "ops": captures every named node of the M=1 graph and the M-row graph with cb_eval and finds
// the first node where row 0 of the M-graph differs from the M=1 node, and the nodes whose
// inputs are equal but whose output differs ("culprits").
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------- capture
struct Node {
    std::string key, name;
    const ggml_tensor * t;
    int64_t ne[4];
    size_t nb[4];
    ggml_type type;
    ggml_op op;
    std::vector<uint8_t> data;
};
struct Cap {
    bool on = false;
    std::vector<Node> nodes;
    std::unordered_map<const ggml_tensor *, int> byptr;
    std::unordered_map<std::string, int> cnt;
    void reset() { nodes.clear(); byptr.clear(); cnt.clear(); }
};
static bool capturable(const ggml_tensor * t) {
    if (t->view_src) return false;
    if (t->op == GGML_OP_NONE) return false;
    if (t->name[0] == 0) return false;
    if (!strncmp(t->name, "cache_", 6)) return false;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_I32) return false;
    if (ggml_nbytes(t) > (64u << 20)) return false;
    return true;
}
static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    Cap * c = (Cap *) ud;
    if (!c->on) return ask ? false : true;
    if (ask) return capturable(t);
    Node n;
    n.name = t->name;
    std::string kb = n.name;
    if (kb.compare(0, 5, "node_") == 0) kb = std::string("~") + ggml_op_name(t->op);   // unnamed nodes: pair by op and order
    int k = c->cnt[kb]++;
    n.key = kb + "#" + std::to_string(k);
    n.t = t; n.type = t->type; n.op = t->op;
    for (int i = 0; i < 4; i++) { n.ne[i] = t->ne[i]; n.nb[i] = t->nb[i]; }
    n.data.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, n.data.data(), 0, n.data.size());
    c->byptr[t] = (int) c->nodes.size();
    c->nodes.push_back(std::move(n));
    return true;
}

// ---------------------------------------------------------------- helpers
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<uint8_t> get_state(llama_context * c, uint32_t flags) {
    size_t n = llama_state_seq_get_size_ext(c, 0, flags);
    std::vector<uint8_t> b(n);
    size_t w = llama_state_seq_get_data_ext(c, b.data(), n, 0, flags);
    b.resize(w);
    return b;
}
static void set_state(llama_context * c, const std::vector<uint8_t> & b) {
    llama_memory_clear(llama_get_memory(c), true);
    size_t r = llama_state_seq_set_data_ext(c, b.data(), b.size(), 0, 0);
    if (r != b.size()) { fprintf(stderr, "set_state failed %zu != %zu\n", r, b.size()); exit(2); }
}
static int decode_tokens(llama_context * c, const llama_token * tok, int n, int pos0, bool all_logits) {
    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; i++) {
        b.token[i] = tok[i]; b.pos[i] = pos0 + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0;
        b.logits[i] = (all_logits || i == n - 1) ? 1 : 0;
    }
    int r = llama_decode(c, b);
    llama_batch_free(b);
    if (r != 0) { fprintf(stderr, "llama_decode failed %d\n", r); exit(3); }
    return r;
}
static void prefill(llama_context * c, const std::vector<llama_token> & T, int P) {
    llama_memory_clear(llama_get_memory(c), true);
    for (int i = 0; i < P; i += 512) {
        int n = std::min(512, P - i);
        decode_tokens(c, T.data() + i, n, i, false);
    }
}
struct Cmp { bool eq; double maxd; int a1, a2; double gap; };
static Cmp compare_logits(const float * ref, const float * x, int V) {
    Cmp r; r.eq = !memcmp(ref, x, sizeof(float) * V);
    double md = 0; int a1 = 0, a2 = 0; float t1 = -INFINITY, t2 = -INFINITY;
    for (int i = 0; i < V; i++) {
        double d = std::fabs((double) ref[i] - (double) x[i]);
        if (d > md) md = d;
        if (x[i] > t1) { t1 = x[i]; a2 = i; }
        if (ref[i] > t2) { t2 = ref[i]; a1 = i; }
    }
    // gap = top1 - top2 of the reference
    float b1 = -INFINITY, b2 = -INFINITY;
    for (int i = 0; i < V; i++) { float v = ref[i]; if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) b2 = v; }
    r.maxd = md; r.a1 = a1; r.a2 = a2; r.gap = b1 - b2;
    return r;
}
static size_t bytes_diff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t d = 0; for (size_t i = 0; i < a.size(); i++) d += a[i] != b[i];
    return d;
}

struct Agg {
    long rows = 0, eq = 0, agree = 0, flips = 0;
    double maxd = 0, sumd = 0, min_flip_gap = 1e30;
    void add(const Cmp & c) {
        rows++; eq += c.eq; agree += (c.a1 == c.a2); flips += (c.a1 != c.a2);
        maxd = std::max(maxd, c.maxd); sumd += c.maxd;
        if (c.a1 != c.a2) min_flip_gap = std::min(min_flip_gap, c.gap);
    }
};
static void print_agg(const char * tag, int M, const char * what, const Agg & a) {
    if (!a.rows) return;
    printf("RESULT %s M=%d %-8s rows=%ld bitwise_equal=%ld (%.1f%%) argmax_agree=%ld/%ld max_abs_diff=%.6g mean_max_abs_diff=%.6g%s",
           tag, M, what, a.rows, a.eq, 100.0 * a.eq / a.rows, a.agree, a.rows, a.maxd, a.sumd / a.rows, "");
    if (a.flips) printf(" min_gap_at_flip=%.4f", a.min_flip_gap);
    printf("\n");
}

// ---------------------------------------------------------------- op compare
struct RowRes { bool comparable = false; int tokdim = -1; std::vector<char> eq; std::vector<double> maxd; };

static double elem_diff(ggml_type t, const uint8_t * a, const uint8_t * b, bool & same) {
    same = !memcmp(a, b, ggml_type_size(t));
    if (same) return 0;
    switch (t) {
        case GGML_TYPE_F32: { float x, y; memcpy(&x, a, 4); memcpy(&y, b, 4); return std::fabs((double) x - (double) y); }
        case GGML_TYPE_F16: { ggml_fp16_t x, y; memcpy(&x, a, 2); memcpy(&y, b, 2); return std::fabs((double) ggml_fp16_to_fp32(x) - (double) ggml_fp16_to_fp32(y)); }
        case GGML_TYPE_BF16: { ggml_bf16_t x, y; memcpy(&x, a, 2); memcpy(&y, b, 2); return std::fabs((double) ggml_bf16_to_fp32(x) - (double) ggml_bf16_to_fp32(y)); }
        case GGML_TYPE_I32: { int32_t x, y; memcpy(&x, a, 4); memcpy(&y, b, 4); return std::fabs((double) x - (double) y); }
        default: return 1;
    }
}
// A = single-token node, B = M-row node
static RowRes compare_node(const Node & A, const Node & B, int M) {
    RowRes r; r.eq.assign(M, 1); r.maxd.assign(M, 0);
    if (A.type != B.type) return r;
    bool same_shape = true; for (int i = 0; i < 4; i++) same_shape &= A.ne[i] == B.ne[i];
    int es = ggml_type_size(A.type);
    if (same_shape) {
        // no token dimension: whole tensor, same for every row
        r.comparable = true; r.tokdim = -1;
        bool eq = true; double md = 0;
        for (int64_t i3 = 0; i3 < A.ne[3]; i3++) for (int64_t i2 = 0; i2 < A.ne[2]; i2++) for (int64_t i1 = 0; i1 < A.ne[1]; i1++) for (int64_t i0 = 0; i0 < A.ne[0]; i0++) {
            bool s; double d = elem_diff(A.type, A.data.data() + i0 * A.nb[0] + i1 * A.nb[1] + i2 * A.nb[2] + i3 * A.nb[3],
                                                 B.data.data() + i0 * B.nb[0] + i1 * B.nb[1] + i2 * B.nb[2] + i3 * B.nb[3], s);
            if (!s) { eq = false; md = std::max(md, d); }
        }
        for (int i = 0; i < M; i++) { r.eq[i] = eq; r.maxd[i] = md; }
        return r;
    }
    int d = -1;
    for (int k = 3; k >= 0; k--) {
        bool ok = A.ne[k] == 1 && B.ne[k] == M;
        for (int j = 0; j < 4; j++) if (j != k && A.ne[j] != B.ne[j]) ok = false;
        if (ok) { d = k; break; }
    }
    if (d < 0) return r;
    r.comparable = true; r.tokdim = d;
    for (int i = 0; i < M; i++) {
        int64_t n[4]; for (int k = 0; k < 4; k++) n[k] = A.ne[k];
        bool eq = true; double md = 0;
        for (int64_t i3 = 0; i3 < n[3]; i3++) for (int64_t i2 = 0; i2 < n[2]; i2++) for (int64_t i1 = 0; i1 < n[1]; i1++) for (int64_t i0 = 0; i0 < n[0]; i0++) {
            int64_t ia[4] = {i0, i1, i2, i3}; int64_t ib[4] = {i0, i1, i2, i3}; ib[d] = i;
            size_t oa = 0, ob = 0; for (int k = 0; k < 4; k++) { oa += ia[k] * A.nb[k]; ob += ib[k] * B.nb[k]; }
            bool s; double df = elem_diff(A.type, A.data.data() + oa, B.data.data() + ob, s);
            if (!s) { eq = false; md = std::max(md, df); }
        }
        r.eq[i] = eq; r.maxd[i] = md;
        (void) es;
    }
    return r;
}
static std::string base_name(const std::string & n) {
    size_t p = n.rfind('-');
    if (p == std::string::npos) return n;
    for (size_t i = p + 1; i < n.size(); i++) if (!isdigit((unsigned char) n[i])) return n;
    return n.substr(0, p);
}

// ---------------------------------------------------------------- main
struct Opts {
    std::string model, text, mode = "logits", tag = "run", dumpdir;
    int P = 96, N = 48, threads = 6, fa = -1, ctx = 1024, nops = 2;
    std::vector<int> Ms = {2, 3, 4, 5, 8, 16};
    std::string tk = "f16";
};
static ggml_type parse_type(const std::string & s) {
    if (s == "f16") return GGML_TYPE_F16;
    if (s == "f32") return GGML_TYPE_F32;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    fprintf(stderr, "bad type\n"); exit(1);
}

int main(int argc, char ** argv) {
    Opts o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto nxt = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing arg\n"); exit(1); } return std::string(argv[++i]); };
        if (a == "-m") o.model = nxt();
        else if (a == "--text") o.text = nxt();
        else if (a == "--mode") o.mode = nxt();
        else if (a == "--tag") o.tag = nxt();
        else if (a == "-P") o.P = atoi(nxt().c_str());
        else if (a == "-N") o.N = atoi(nxt().c_str());
        else if (a == "-t") o.threads = atoi(nxt().c_str());
        else if (a == "--fa") o.fa = atoi(nxt().c_str());
        else if (a == "-c") o.ctx = atoi(nxt().c_str());
        else if (a == "--nops") o.nops = atoi(nxt().c_str());
        else if (a == "--kv") o.tk = nxt();
        else if (a == "--Ms") { o.Ms.clear(); std::stringstream ss(nxt()); std::string x; while (std::getline(ss, x, ',')) o.Ms.push_back(atoi(x.c_str())); }
        else { fprintf(stderr, "unknown %s\n", a.c_str()); return 1; }
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(o.model.c_str(), mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);

    std::ifstream f(o.text); std::stringstream ss; ss << f.rdbuf(); std::string text = ss.str();
    std::vector<llama_token> T(text.size() + 16);
    int nt = llama_tokenize(vocab, text.c_str(), text.size(), T.data(), T.size(), true, false);
    if (nt < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    T.resize(nt);
    if ((int) T.size() < o.P + o.N + 1) { fprintf(stderr, "text has %zu tokens, need %d\n", T.size(), o.P + o.N + 1); return 1; }
    printf("INFO tag=%s model=%s tokens_in_text=%zu P=%d N=%d V=%d threads=%d fa=%d kv=%s\n", o.tag.c_str(), o.model.c_str(), T.size(), o.P, o.N, V, o.threads, o.fa, o.tk.c_str());

    Cap cap;
    auto make_ctx = [&](bool with_cb) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = o.ctx; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 1;
        cp.n_threads = o.threads; cp.n_threads_batch = o.threads;
        cp.flash_attn_type = (llama_flash_attn_type) o.fa;
        cp.type_k = parse_type(o.tk); cp.type_v = parse_type(o.tk);
        if (with_cb) { cp.cb_eval = cb_eval; cp.cb_eval_user_data = &cap; }
        llama_context * c = llama_init_from_model(model, cp);
        if (!c) { fprintf(stderr, "ctx failed\n"); exit(1); }
        return c;
    };
    const int P = o.P, N = o.N;

    if (o.mode == "logits") {
        llama_context * A = make_ctx(false);
        llama_context * B = make_ctx(false);

        // pass 1: plain rollout, reference logits and final state
        std::vector<float> ref((size_t) N * V);
        prefill(A, T, P);
        auto S0 = get_state(A, 0);
        double t0 = now_s();
        for (int j = 0; j < N; j++) {
            decode_tokens(A, &T[P + j], 1, P + j, true);
            memcpy(&ref[(size_t) j * V], llama_get_logits_ith(A, 0), sizeof(float) * V);
        }
        printf("INFO plain decode %.2f s for %d tokens (%.2f tok/s), state bytes full=%zu partial=%zu\n", now_s() - t0, N,
               N / (now_s() - t0), S0.size(), get_state(A, 1).size());
        auto Send_full = get_state(A, 0);
        auto Send_part = get_state(A, 1);

        // control: prefill in a second context gives the same state, bitwise
        prefill(B, T, P);
        printf("RESULT %s control prefill_state_bitwise_equal=%d\n", o.tag.c_str(), (int) (get_state(B, 0) == S0));

        // pass 2: plain again, with state snapshots, and the restored-state block runs
        struct Pending { int M, target; std::vector<uint8_t> full, part; };
        std::vector<Pending> pending;
        std::map<int, Agg> blk_row0, blk_rest, blk_all;
        std::map<int, long> st_full_eq, st_part_eq, st_n;
        std::map<int, double> st_full_frac, st_part_frac;
        Agg plain2, restored1;
        prefill(A, T, P);
        auto cur = get_state(A, 0);
        for (int j = 0; j <= N; j++) {
            // compare pending block end states with the plain state after j steps
            std::vector<uint8_t> curp;
            bool need_part = false; for (auto & p : pending) if (p.target == j) need_part = true;
            if (need_part) curp = get_state(A, 1);
            for (auto it = pending.begin(); it != pending.end();) {
                if (it->target == j) {
                    st_n[it->M]++;
                    size_t df = bytes_diff(it->full, cur), dp = bytes_diff(it->part, curp);
                    st_full_eq[it->M] += (df == 0); st_part_eq[it->M] += (dp == 0);
                    st_full_frac[it->M] += (double) df / cur.size(); st_part_frac[it->M] += (double) dp / std::max<size_t>(1, curp.size());
                    it = pending.erase(it);
                } else ++it;
            }
            if (j == N) break;
            { // control: state restored from a snapshot, then a single-token decode must give the plain bits
                set_state(B, cur);
                decode_tokens(B, &T[P + j], 1, P + j, true);
                restored1.add(compare_logits(&ref[(size_t) j * V], llama_get_logits_ith(B, 0), V));
            }
            for (int M : o.Ms) {
                if (M < 2 || j % M != 0 || j + M > N) continue;
                set_state(B, cur);
                decode_tokens(B, &T[P + j], M, P + j, true);
                for (int r = 0; r < M; r++) {
                    Cmp c = compare_logits(&ref[(size_t) (j + r) * V], llama_get_logits_ith(B, r), V);
                    (r == 0 ? blk_row0 : blk_rest)[M].add(c); blk_all[M].add(c);
                }
                Pending p; p.M = M; p.target = j + M; p.full = get_state(B, 0); p.part = get_state(B, 1);
                pending.push_back(std::move(p));
            }
            decode_tokens(A, &T[P + j], 1, P + j, true);
            plain2.add(compare_logits(&ref[(size_t) j * V], llama_get_logits_ith(A, 0), V));
            cur = get_state(A, 0);
        }
        print_agg(o.tag.c_str(), 1, "plain-rerun", plain2);
        print_agg(o.tag.c_str(), 1, "restored-M1", restored1);
        for (int M : o.Ms) {
            print_agg(o.tag.c_str(), M, "blk-all", blk_all[M]);
            print_agg(o.tag.c_str(), M, "blk-row0", blk_row0[M]);
            print_agg(o.tag.c_str(), M, "blk-row>0", blk_rest[M]);
            if (st_n[M]) printf("RESULT %s M=%d state-after-block blocks=%ld full_state_bitwise_equal=%ld partial(recurrent)_bitwise_equal=%ld mean_frac_bytes_differing full=%.6f partial=%.6f\n",
                                o.tag.c_str(), M, st_n[M], st_full_eq[M], st_part_eq[M], st_full_frac[M] / st_n[M], st_part_frac[M] / st_n[M]);
        }
        fflush(stdout);

        // pass 3: drift (never restore)
        for (int M : o.Ms) {
            if (M < 2) continue;
            prefill(B, T, P);
            Agg all; int steps = 0;
            for (int j = 0; j + M <= N; j += M) {
                decode_tokens(B, &T[P + j], M, P + j, true);
                for (int r = 0; r < M; r++) all.add(compare_logits(&ref[(size_t) (j + r) * V], llama_get_logits_ith(B, r), V));
                steps = j + M;
            }
            print_agg(o.tag.c_str(), M, "drift", all);
            if (steps == N) {
                auto F = get_state(B, 0), Pt = get_state(B, 1);
                printf("RESULT %s M=%d drift-final-state full_bytes_differing=%.6f partial_bytes_differing=%.6f\n", o.tag.c_str(), M,
                       (double) bytes_diff(F, Send_full) / Send_full.size(), (double) bytes_diff(Pt, Send_part) / std::max<size_t>(1, Send_part.size()));
            }
            fflush(stdout);
        }
        llama_free(A); llama_free(B);
    } else if (o.mode == "ops") {
        llama_context * A = make_ctx(true);
        std::vector<int> positions;
        for (int i = 0; i < o.nops; i++) positions.push_back(i * std::max(1, (N - 16) / std::max(1, o.nops - 1)));
        for (int j : positions) {
            // state at step j from the plain run (no callback)
            cap.on = false;
            prefill(A, T, P);
            for (int s = 0; s < j; s++) decode_tokens(A, &T[P + s], 1, P + s, true);
            auto S = get_state(A, 0);
            // reference logits for step j (callback off)
            decode_tokens(A, &T[P + j], 1, P + j, true);
            std::vector<float> lg0(llama_get_logits_ith(A, 0), llama_get_logits_ith(A, 0) + V);
            // M=1 with capture
            set_state(A, S); cap.reset(); cap.on = true;
            decode_tokens(A, &T[P + j], 1, P + j, true);
            cap.on = false;
            Cmp sanity = compare_logits(lg0.data(), llama_get_logits_ith(A, 0), V);
            printf("OPS j=%d M=1 captured_nodes=%zu logits_equal_with_and_without_callback=%d\n", j, cap.nodes.size(), (int) sanity.eq);
            std::vector<Node> capA = std::move(cap.nodes);
            std::unordered_map<std::string, int> idxA; for (size_t i = 0; i < capA.size(); i++) idxA[capA[i].key] = i;
            for (int M : o.Ms) {
                if (M < 2) continue;
                set_state(A, S); cap.reset(); cap.on = true;
                decode_tokens(A, &T[P + j], M, P + j, true);
                cap.on = false;
                // plain logits for rows 0..M-1 are not available here; row 0 vs M=1 is what we need
                std::vector<RowRes> rr(cap.nodes.size());
                long n_cmp = 0, n_skip = 0, n_diff0 = 0, n_culprit0 = 0;
                std::string first_diff = "", skipped_b;
                struct Agg2 { long n = 0, diff0 = 0, cul0 = 0, diffany = 0; double maxd0 = 0; ggml_op op = GGML_OP_NONE; std::string wt; };
                std::map<std::string, Agg2> agg; std::vector<std::string> order;
                for (size_t i = 0; i < cap.nodes.size(); i++) {
                    const Node & B = cap.nodes[i];
                    auto it = idxA.find(B.key);
                    if (it == idxA.end()) { n_skip++; skipped_b += B.name + ','; continue; }
                    rr[i] = compare_node(capA[it->second], B, M);
                    if (!rr[i].comparable) { n_skip++; continue; }
                    n_cmp++;
                    bool d0 = !rr[i].eq[0];
                    bool anyd = false; for (int r = 0; r < M; r++) anyd |= !rr[i].eq[r];
                    // are all inputs row-0 equal?
                    bool inputs_eq = true, unknown = false;
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        const ggml_tensor * sr = B.t->src[s]; if (!sr) continue;
                        const ggml_tensor * q = sr; const RowRes * res = nullptr;
                        for (int depth = 0; q && depth < 8; depth++) {
                            auto f = cap.byptr.find(q);
                            if (f != cap.byptr.end()) { res = &rr[f->second]; break; }
                            q = q->view_src;
                        }
                        if (res) { if (!res->comparable) unknown = true; else if (!res->eq[0]) inputs_eq = false; }
                    }
                    std::string bn = base_name(B.name);
                    if (!agg.count(bn)) { order.push_back(bn); agg[bn].op = B.op; if ((B.op == GGML_OP_MUL_MAT || B.op == GGML_OP_MUL_MAT_ID) && B.t->src[0]) agg[bn].wt = ggml_type_name(B.t->src[0]->type); }
                    auto & g = agg[bn]; g.n++; g.diffany += anyd;
                    if (d0) {
                        g.diff0++; n_diff0++; g.maxd0 = std::max(g.maxd0, rr[i].maxd[0]);
                        if (first_diff.empty()) first_diff = B.name + " (" + ggml_op_name(B.op) + ")";
                        if (inputs_eq && !unknown) { g.cul0++; n_culprit0++; }
                    }
                }
                printf("OPS j=%d M=%d nodes=%zu compared=%ld skipped(shape/name mismatch)=%ld row0_differing=%ld row0_culprit(inputs equal, output differs)=%ld first_row0_diff=%s\n",
                       j, M, cap.nodes.size(), n_cmp, n_skip, n_diff0, n_culprit0, first_diff.empty() ? "none" : first_diff.c_str());
                for (auto & bn : order) {
                    auto & g = agg[bn];
                    if (g.diffany == 0) continue;
                    printf("OPS   j=%d M=%d %-28s w=%-8s op=%-14s instances=%ld row0_differs=%ld culprit_row0=%ld any_row_differs=%ld max_abs_row0=%.3g\n", j, M, bn.c_str(), g.wt.c_str(), ggml_op_name(g.op), g.n, g.diff0, g.cul0, g.diffany, g.maxd0);
                }
                printf("OPS   j=%d M=%d no-counterpart-in-M1-graph: %.1500s\n", j, M, skipped_b.c_str());
                // nodes that never differ in any row, for the record
                std::string same;
                for (auto & bn : order) if (agg[bn].diffany == 0) same += bn + ",";
                printf("OPS   j=%d M=%d identical-in-all-rows: %s\n", j, M, same.c_str());
                fflush(stdout);
            }
        }
        llama_free(A);
    }
    llama_model_free(model);
    return 0;
}
