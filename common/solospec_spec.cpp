// SPDX-License-Identifier: Apache-2.0
// SoloSpec drafter on llama.cpp b13171. See solospec_spec.h for the contract.
#include "solospec_spec.h"
#include "solospec_api_contract.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <charconv>
#include <cstring>
#include <cstdlib>
#include <array>

namespace {

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// Muse uses pos[0] for both token and raw embedding rows.
bool set_row_pos(llama_batch_ext * b, int32_t idx, llama_pos p) {
    const llama_pos pos[4] = {p, p, p, 0};
    return llama_batch_ext_set_pos(b, idx, pos);
}

} // namespace

// Sort one compact candidate row (score desc, then token id asc), discard
// MASK, and keep at most R ids/scores. Fail closed on bad ranges/counts or
// non-finite scores; ids is empty on failure.
bool solospec_top_r_from_candidates(const float * scores, const llama_token * tokens, int32_t count,
                           int32_t n_vocab, llama_token mask_id, int32_t R,
                           std::vector<llama_token> & ids, std::vector<float> & vals) {
    ids.clear();
    vals.clear();
    if (!scores || !tokens || count < 1 || R < 1 || n_vocab < 1) return false;
    std::vector<int32_t> order((size_t) count);
    for (int32_t j = 0; j < count; ++j) {
        if (tokens[j] < 0 || tokens[j] >= n_vocab || !std::isfinite(scores[j])) return false;
        order[(size_t) j] = j;
    }
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return scores[a] == scores[b] ? tokens[a] < tokens[b] : scores[a] > scores[b];
    });
    for (int32_t j = 0; j < count && (int32_t) ids.size() < R; ++j) {
        const int32_t idx = order[(size_t) j];
        if (tokens[idx] != mask_id) {
            if (!ids.empty() && ids.back() == tokens[idx]) return false;
            ids.push_back(tokens[idx]);
            vals.push_back(scores[idx]);
        }
    }
    return (int32_t) ids.size() == R;
}

bool solospec_enabled(const char * env) {
    const char * value = std::getenv(env);
    return value && std::strcmp(value, "1") == 0;
}

bool solospec_metadata(const llama_model * model, llama_adapter_lora * adapter,
                       solospec_config & cfg, std::string * err) {
    auto fail = [&](const std::string & why) { if (err) *err = why; return false; };
    // Muse-Glimmer 1.5 gates (native in the driver; no text staging): arch, the
    // QAT MASK id/text, and an explicit adapter mode. Both training modes are
    // accepted - the entry point, not the adapter provenance, selects the round.
    char arch[64] = {};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch);
    if (std::strcmp(arch, "muse-glimmer") != 0) return fail("expected a muse-glimmer base");
    const int mask = 201818;
    const auto * vocab = llama_model_get_vocab(model);
    if (mask >= llama_vocab_n_tokens(vocab) ||
        std::strcmp(llama_vocab_get_text(vocab, mask), "<|reserved_special_token_1818|>") != 0) {
        return fail("base vocabulary does not have <|reserved_special_token_1818|> at the expected MASK id");
    }
    {
        char mode[32] = {};
        const int n = llama_adapter_meta_val_str(adapter, "adapter.solospec.mode", mode, sizeof mode);
        if (n < 0 || n >= (int) sizeof mode ||
            (std::strcmp(mode, "onepass") != 0 && std::strcmp(mode, "twopass") != 0)) {
            return fail("adapter.solospec.mode must be onepass or twopass");
        }
    }
    if (cfg.mask_id != LLAMA_TOKEN_NULL && cfg.mask_id != mask) return fail("wrong MASK override");
    bool width_seen = false, mask_seen = cfg.mask_id == mask;
    for (const char * key : {"solospec.width", "adapter.solospec.width", "solospec.default_width",
                             "adapter.solospec.default_width", "solospec.mask_token_id", "adapter.solospec.mask_token_id"}) {
        char buf[64];
        const int n = llama_adapter_meta_val_str(adapter, key, buf, sizeof buf);
        if (n < 0) continue;
        if (!n || n >= (int) sizeof buf) return fail(std::string("invalid ") + key);
        const bool is_mask = std::strstr(key, "mask_token_id") != nullptr;
        int value = -1;
        const auto parsed = std::from_chars(buf, buf + n, value);
        if (parsed.ec != std::errc() || parsed.ptr != buf + n || value != (is_mask ? mask : cfg.width)) {
            return fail(std::string("invalid or conflicting ") + key);
        }
        (is_mask ? mask_seen : width_seen) = true;
    }
    if (!width_seen || !mask_seen) return fail("missing adapter width or MASK id");
    cfg.mask_id = mask;
    return true;
}

std::string solospec_check(llama_context * ctx, const solospec_config & cfg) {
    if (!ctx) {
        return "no context";
    }
    const llama_model * model = llama_get_model(ctx);
    if (llama_model_is_hybrid(model) || llama_model_is_recurrent(model)) {
        return "Muse SoloSpec needs an attention-only model";
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (cfg.width < 2) {
        return "width must be >= 2 (row 0 is the pending token)";
    }
    if (cfg.mask_id < 0 || cfg.mask_id >= n_vocab) {
        return "mask_id outside the vocabulary";
    }
    if (cfg.carry_k < 0 || cfg.carry_k > 64) {
        return "carry_k must be in [0, 64]";
    }
    if (cfg.draft_top_r < 0 || cfg.draft_top_r > 64) {
        return "draft_top_r must be in [0, 64]";
    }
    if (cfg.draft_top_r > 0 && !cfg.onepass) {
        return "draft_top_r requires onepass packed mode";
    }
    if (cfg.suppress_d0 && !cfg.onepass) {
        return "suppress_d0 requires onepass packed mode";
    }
    if (cfg.sibling_count != 0) {
        if (cfg.sibling_count != 3 && cfg.sibling_count != 4) {
            return "sibling_count must be 0, 3 or 4 (fixed S3_root/S4 menus)";
        }
        if (!cfg.onepass) {
            return "sibling rounds require onepass packed mode";
        }
        if (!cfg.drop_p_prime) {
            return "sibling packed layout is drop_p_prime only";
        }
        if (cfg.draft_top_r < 4) {
            return "sibling rounds need draft_top_r >= 4 (menus use ranks 2..4)";
        }
    }
    if (cfg.onepass) {
        // P5 hardwires the packed seq ids and needs the packed block in one ubatch.
        // draft_width==0 is the old symmetric default D=width-1 (so width>=3);
        // an explicit draft_width is the asymmetric form and needs V>=2, D>=2.
        const int32_t draft = cfg.draft_width ? cfg.draft_width : cfg.width - 1;
        if (cfg.width < 2 || draft < 2) {
            return "onepass needs V>=2 and D>=2 (symmetric default D=V-1 needs V>=3)";
        }
        if (cfg.seq_main != 0 || cfg.seq_draft != 1 || cfg.seq_pprime != 2) {
            return "onepass requires seq_main=0, seq_draft=1, seq_pprime=2 (P5 packed layout)";
        }
        if (llama_n_seq_max(ctx) < 3) {
            return "onepass needs n_seq_max >= 3 for V/D/P' sequences";
        }
        if (cfg.sibling_count > 0 &&
            llama_n_seq_max(ctx) < (uint32_t) (2 + cfg.sibling_count)) {
            return "sibling rounds need n_seq_max >= 2+S for V/D/sibling sequences";
        }
        if (cfg.sibling_count > 0 &&
            solospec_onepass_rows_vsd(cfg.width, cfg.sibling_count, draft, cfg.drop_p_prime) < 0) {
            return "sibling packed shape invalid (V,D <= 12, V+S+D <= 24, drop only)";
        }
    }
    if (cfg.seq_main == cfg.seq_draft || cfg.seq_main < 0 || cfg.seq_draft < 0) {
        return "seq_main and seq_draft must be distinct and >= 0";
    }
    if (llama_n_seq_max(ctx) < (uint32_t) std::max(cfg.seq_main, cfg.seq_draft) + 1) {
        return "n_seq_max too small for seq_main/seq_draft";
    }
    if (cfg.onepass) {
        const int32_t draft = cfg.draft_width ? cfg.draft_width : cfg.width - 1;
        const int32_t rows  = cfg.sibling_count > 0
                                  ? solospec_onepass_rows_vsd(cfg.width, cfg.sibling_count, draft,
                                                              cfg.drop_p_prime)
                                  : solospec_onepass_rows_vd(cfg.width, draft, cfg.drop_p_prime);
        if ((int32_t) llama_n_ubatch(ctx) < rows) {
            return "n_ubatch must fit the whole packed block (V+D, V+S+D or V+D+1 rows in one ubatch)";
        }
    } else if (llama_n_ubatch(ctx) <= (uint32_t) cfg.width) {
        return "n_ubatch must exceed the two-pass width";
    }
    // kv_unified has no getter; with it n_ctx_seq == n_ctx (llama-context.cpp:408-413)
    if (llama_n_ctx_seq(ctx) != llama_n_ctx(ctx)) {
        return "kv_unified must be true: otherwise seq_cp copies the prefix KV across streams";
    }
    // a Hadamard-latent token table is rotated in the graph for token rows only (llama-graph.cpp:2892);
    // raw embedding rows from llama_model_get_tok_embd_rows would then be in the wrong basis.
    char buf[64];
    if (cfg.carry_k >= 2 && llama_model_meta_val_str(model, "prism.hadamard.version", buf, sizeof(buf)) >= 0) {
        return "base GGUF has a Hadamard-latent token table (prism.hadamard.*): soft carry rows are unsupported";
    }
    return "";
}

bool solospec_init(solospec_drafter & d, llama_context * ctx, llama_adapter_lora * adapter,
                   const solospec_config & cfg, std::string * err) {
    const std::string why = solospec_check(ctx, cfg);
    if (!why.empty()) {
        if (err) *err = why;
        return false;
    }
    if (!adapter) {
        if (err) *err = "no adapter";
        return false;
    }
    d.ctx     = ctx;
    d.model   = llama_get_model(ctx);
    d.adapter = adapter;
    d.cfg     = cfg;
    d.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(d.model));
    d.n_embd  = llama_model_n_embd_inp(d.model);
    d.batch   = llama_batch_ext_init(ctx);
    d.emb_rows.assign((size_t) std::max(cfg.carry_k, 1) * d.n_embd, 0.0f);
    d.emb_mix.assign((size_t) d.n_embd, 0.0f);
    d.ms = solospec_draft_ms();
    d.oms = solospec_onepass_ms();
    if (!d.batch) return false;
    if (cfg.carry_k >= 2 && solospec_enabled("LLAMA_SOLOSPEC_P2")) {
        // The number of token rows is a graph dimension. A changing commit length
        // must not alternate token-only, mixed-2, mixed-3, ... draft graphs.
        d.mask_embd.resize(d.n_embd);
        if (llama_model_get_tok_embd_rows(d.model, &cfg.mask_id, 1, d.mask_embd.data()) != (uint32_t) d.n_embd) {
            if (err) *err = "MASK embedding unavailable";
            solospec_free(d);
            return false;
        }
    }
    if (solospec_enabled("LLAMA_SOLOSPEC_P4")) {
#ifdef LLAMA_SOLOSPEC_SAMPLERS
        auto params = llama_sampler_chain_default_params();
        params.solospec = true;
        bool ok = true;
        d.verify_sampler = llama_sampler_chain_init(params);
        if (!d.verify_sampler) {
            ok = false;
        } else {
            llama_sampler_chain_add(d.verify_sampler, llama_sampler_init_top_k(cfg.carry_k + 1));
            llama_sampler_chain_add(d.verify_sampler, llama_sampler_init_greedy());
        }
        if (cfg.draft_top_r > 0) {
            // Unbiased compact ranks on seq_draft: no MASK bias (MASK is
            // discarded after sorting); rank 1 is derived from the candidate
            // list by the reader, never from the sampled id.
            d.draft_topr_sampler = llama_sampler_chain_init(params);
            if (!d.draft_topr_sampler) {
                ok = false;
            } else {
                llama_sampler_chain_add(d.draft_topr_sampler,
                                        llama_sampler_init_top_k(cfg.draft_top_r + 1));
                llama_sampler_chain_add(d.draft_topr_sampler, llama_sampler_init_greedy());
            }
        } else {
            d.draft_sampler = llama_sampler_chain_init(params);
            if (!d.draft_sampler) {
                ok = false;
            } else {
                const llama_logit_bias bias = {cfg.mask_id, -INFINITY};
                llama_sampler_chain_add(d.draft_sampler,
                                        llama_sampler_init_logit_bias(d.n_vocab, 1, &bias));
                llama_sampler_chain_add(d.draft_sampler, llama_sampler_init_greedy());
            }
        }
        // Distinct unbiased greedy chain per sibling seq (teacher = plain
        // argmax of the sibling row; MASK is not re-banned here).
        d.sibling_samplers.assign((size_t) std::max(cfg.sibling_count, 0), nullptr);
        for (int32_t a = 0; a < cfg.sibling_count; ++a) {
            llama_sampler * chain = llama_sampler_chain_init(params);
            if (!chain) {
                ok = false;
            } else {
                llama_sampler_chain_add(chain, llama_sampler_init_greedy());
                d.sibling_samplers[(size_t) a] = chain;
            }
        }
        llama_sampler * draft_chain = cfg.draft_top_r > 0 ? d.draft_topr_sampler : d.draft_sampler;
        ok = ok && d.verify_sampler && llama_set_sampler(ctx, cfg.seq_main, d.verify_sampler);
        ok = ok && draft_chain && llama_set_sampler(ctx, cfg.seq_draft, draft_chain);
        for (int32_t a = 0; a < cfg.sibling_count; ++a) {
            ok = ok && d.sibling_samplers[(size_t) a] &&
                 llama_set_sampler(ctx, cfg.seq_pprime + a, d.sibling_samplers[(size_t) a]);
        }
        if (ok) return true;
        if (err) *err = "backend cannot execute all SoloSpec sampler chains";
#else
        if (err) *err = "P4 requires p4-samplers.patch";
#endif
        solospec_free(d);
        return false;
    }
    return true;
}

void solospec_free(solospec_drafter & d) {
    const bool has_samplers = d.draft_sampler || d.verify_sampler || d.draft_topr_sampler ||
                              !d.sibling_samplers.empty();
    if (has_samplers && d.ctx) {
        llama_synchronize(d.ctx);
        if (d.verify_sampler) llama_set_sampler(d.ctx, d.cfg.seq_main, nullptr);
        if (d.draft_sampler || d.draft_topr_sampler) {
            llama_set_sampler(d.ctx, d.cfg.seq_draft, nullptr);
        }
        for (size_t a = 0; a < d.sibling_samplers.size(); ++a) {
            if (d.sibling_samplers[a]) {
                llama_set_sampler(d.ctx, d.cfg.seq_pprime + (llama_seq_id) a, nullptr);
            }
        }
    }
    if (d.draft_sampler) llama_sampler_free(d.draft_sampler);
    if (d.verify_sampler) llama_sampler_free(d.verify_sampler);
    if (d.draft_topr_sampler) llama_sampler_free(d.draft_topr_sampler);
    for (llama_sampler * chain : d.sibling_samplers) {
        if (chain) llama_sampler_free(chain);
    }
    d.draft_sampler = d.verify_sampler = d.draft_topr_sampler = nullptr;
    d.sibling_samplers.clear();
    d.mask_embd.clear();
    solospec_clear_carry(d);
    if (d.batch) {
        llama_batch_ext_free(d.batch);
        d.batch = nullptr;
    }
}

void solospec_topk(const float * logits, int32_t n_vocab, llama_token mask_id, int32_t k,
                   std::vector<llama_token> & ids, std::vector<float> & vals) {
    // one pass over the vocabulary keeping the k best in descending order; ties keep the lower id
    // (ids arrive in increasing order and an equal value never displaces an earlier one). MASK is
    // skipped. Same result as a partial sort by (logit desc, id asc), without an n_vocab index array.
    k = std::max<int32_t>(1, std::min<int32_t>(k, n_vocab - 1));
    ids.clear();
    vals.clear();
    ids.reserve(k);
    vals.reserve(k);
    float floor_val = -INFINITY;
    constexpr int32_t block = 64;
    for (int32_t b0 = 0; b0 < n_vocab; b0 += block) {
        const int32_t b1 = std::min(n_vocab, b0 + block);
        if ((int32_t) ids.size() == k) {
            // once k are kept, most blocks hold nothing above the floor: a branch-free scan skips them
            int hit = 0;
            for (int32_t v = b0; v < b1; ++v) {
                hit |= logits[v] > floor_val;
            }
            if (!hit) {
                continue;
            }
        }
        for (int32_t v = b0; v < b1; ++v) {
            const float x = logits[v];
            if (v == mask_id || ((int32_t) ids.size() == k && !(x > floor_val))) {
                continue;
            }
            int32_t j = (int32_t) ids.size();
            if (j < k) {
                ids.push_back(v);
                vals.push_back(x);
            } else {
                j = k - 1;
            }
            while (j > 0 && vals[j - 1] < x) {
                ids[j]  = ids[j - 1];
                vals[j] = vals[j - 1];
                --j;
            }
            ids[j]  = v;
            vals[j] = x;
            if ((int32_t) ids.size() == k) {
                floor_val = vals[k - 1];
            }
        }
    }
}

bool solospec_soft_row(solospec_drafter & d, const std::vector<llama_token> & ids,
                       const std::vector<float> & vals, float * out) {
    const size_t k = ids.size();
    if (k == 0 || vals.size() != k) {
        return false;
    }
    if (d.emb_rows.size() < k * (size_t) d.n_embd) {
        d.emb_rows.resize(k * (size_t) d.n_embd);
    }
    if (llama_model_get_tok_embd_rows(d.model, ids.data(), (uint32_t) k, d.emb_rows.data()) != k * (uint32_t) d.n_embd) {
        return false;
    }
    // softmax over the k kept logits (reference_np.py carry_embed)
    const float mx = *std::max_element(vals.begin(), vals.end());
    std::array<double, 64> w;
    if (k > w.size()) return false;
    double z = 0.0;
    for (size_t j = 0; j < k; ++j) {
        w[j] = std::exp((double) vals[j] - mx);
        z += w[j];
    }
    for (int32_t e = 0; e < d.n_embd; ++e) {
        double acc = 0.0;
        for (size_t j = 0; j < k; ++j) {
            acc += w[j] * d.emb_rows[j * d.n_embd + e];
        }
        out[e] = (float) (acc / z);
    }
    return true;
}

void solospec_clear_carry(solospec_drafter & d) {
    d.carry_ids.clear();
    d.carry_logits.clear();
}

void solospec_set_carry(solospec_drafter & d, const std::vector<const float *> & rows) {
    solospec_clear_carry(d);
    if (d.cfg.carry_k <= 0) {
        return;
    }
    int32_t slots = d.cfg.width - 1;
    if (d.cfg.onepass && d.cfg.draft_width > 0) slots = d.cfg.draft_width;
    const size_t n = std::min(rows.size(), (size_t) std::max(slots, 0));
    d.carry_ids.resize(n);
    d.carry_logits.resize(n);
    for (size_t i = 0; i < n; ++i) {
        solospec_topk(rows[i], d.n_vocab, d.cfg.mask_id, d.cfg.carry_k, d.carry_ids[i], d.carry_logits[i]);
    }
}

bool solospec_capture(solospec_drafter & d, int32_t first, int32_t end) {
    const int k = d.cfg.carry_k;
    if (!k || first >= end) {
        solospec_clear_carry(d);
        return true;
    }
    d.carry_ids.resize(end - first);
    d.carry_logits.resize(end - first);
    for (int i = first; i < end; ++i) {
        auto & ids = d.carry_ids[i - first];
        auto & vals = d.carry_logits[i - first];
        if (!d.verify_sampler) {
            const float * row = llama_get_logits_ith(d.ctx, i);
            if (!row) { solospec_clear_carry(d); return false; }
            solospec_topk(row, d.n_vocab, d.cfg.mask_id, k, ids, vals);
            continue;
        }
        const float * row = llama_get_sampled_logits_ith(d.ctx, i);
        const auto * tokens = llama_get_sampled_candidates_ith(d.ctx, i);
        if (!row || !tokens || llama_get_sampled_logits_count_ith(d.ctx, i) != (uint32_t) k + 1 ||
            llama_get_sampled_candidates_count_ith(d.ctx, i) != (uint32_t) k + 1) {
            solospec_clear_carry(d);
            return false;
        }
        // ggml_top_k returns an unordered set. One extra entry is sufficient
        // even when MASK is the best verify token (it is only banned in carry).
        std::array<int, 65> order;
        for (int j = 0; j <= k; ++j) {
            if (tokens[j] < 0 || tokens[j] >= d.n_vocab || !std::isfinite(row[j])) {
                solospec_clear_carry(d);
                return false;
            }
            order[j] = j;
        }
        std::sort(order.begin(), order.begin() + k + 1, [&](int a, int b) {
            return row[a] == row[b] ? tokens[a] < tokens[b] : row[a] > row[b];
        });
        ids.clear(); vals.clear();
        for (int j = 0; j <= k && (int) ids.size() < k; ++j) {
            const int idx = order[j];
            if (tokens[idx] != d.cfg.mask_id) { ids.push_back(tokens[idx]); vals.push_back(row[idx]); }
        }
        if ((int) ids.size() != k) { solospec_clear_carry(d); return false; }
    }
    return true;
}

bool solospec_onepass_capture_vd(solospec_drafter & d, int32_t kept, int32_t V, int32_t D) {
    if (V < 2 || D < 2 || kept < 1 || kept > V) return false;
    return solospec_capture(d, kept, std::min(kept + D, V - 1));
}

bool solospec_capture_vsd(solospec_drafter & d, int32_t kept, int32_t V, int32_t D, bool side_promoted) {
    if (side_promoted) {
        // No correctly aligned soft slot exists off the promoted sibling
        // path, and no sibling logits ever enter the carry.
        solospec_clear_carry(d);
        return true;
    }
    return solospec_onepass_capture_vd(d, kept, V, D);
}

bool solospec_sibling_menu(int32_t S, std::vector<int32_t> & depths, std::vector<int32_t> & ranks) {
    depths.clear();
    ranks.clear();
    if (S != 3 && S != 4) return false;
    for (int a = 0; a < S; ++a) {
        depths.push_back(solospec_sibling_depth(S, a));
        ranks.push_back(solospec_sibling_rank(S, a));
    }
    return true;
}

int32_t solospec_sibling_depth(int32_t S, int32_t a) {
    if ((S != 3 && S != 4) || a < 0 || a >= S) return -1;
    return a == 3 ? 2 : 1;
}

int32_t solospec_sibling_rank(int32_t S, int32_t a) {
    if ((S != 3 && S != 4) || a < 0 || a >= S) return -1;
    return a == 3 ? 2 : 2+a;
}

int32_t solospec_onepass_rows_vsd(int32_t V, int32_t S, int32_t D, bool drop_p_prime) {
    if (S == 0) return solospec_onepass_rows_vd(V, D, drop_p_prime);
    if ((S != 3 && S != 4) || (S == 4 && V < 3) || !drop_p_prime) return -1;
    if (V < 2 || V > 12 || D < 2 || D > 12) return -1;
    const int32_t rows = V + S + D;
    return rows <= 24 ? rows : -1;
}

int32_t solospec_onepass_lora_row_start_vsd(int32_t V, int32_t S, int32_t D, bool drop_p_prime) {
    if (S == 0) return solospec_onepass_lora_row_start_vd(V, D, drop_p_prime);
    if (solospec_onepass_rows_vsd(V, S, D, drop_p_prime) < 0) return -1;
    return V + S + (drop_p_prime ? 0 : 1);
}

bool solospec_sibling_fill(const std::vector<std::vector<llama_token>> & prev_topr_ids,
                           const std::vector<char> & prev_topr_valid, int32_t prev_kept,
                           int32_t S, llama_token mask_id,
                           std::vector<llama_token> & sibling_tokens,
                           std::vector<char> & sibling_valid) {
    std::vector<int32_t> depths, ranks;
    sibling_tokens.clear();
    sibling_valid.clear();
    if (!solospec_sibling_menu(S, depths, ranks) || mask_id < 0) return false;
    sibling_tokens.assign((size_t) S, mask_id);
    sibling_valid.assign((size_t) S, 0);
    if (prev_kept < 1) return true; // first round: every slot is an inert dummy
    for (int32_t a = 0; a < S; ++a) {
        const int32_t di = prev_kept + depths[(size_t) a] - 1; // D row that proposed proposal[depth]
        if (di < 0 || di >= (int32_t) prev_topr_ids.size() || di >= (int32_t) prev_topr_valid.size() ||
            !prev_topr_valid[(size_t) di]) {
            continue;
        }
        const int32_t idx = ranks[(size_t) a] - 1;
        if (idx < 0 || idx >= (int32_t) prev_topr_ids[(size_t) di].size()) continue;
        const llama_token tok = prev_topr_ids[(size_t) di][(size_t) idx];
        if (tok < 0 || tok == mask_id || tok == prev_topr_ids[(size_t) di].front()) continue;
        bool dup = false;
        for (int32_t b = 0; b < a; ++b) {
            if (sibling_valid[(size_t) b] && depths[(size_t) b] == depths[(size_t) a] &&
                sibling_tokens[(size_t) b] == tok) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        sibling_tokens[(size_t) a] = tok;
        sibling_valid[(size_t) a] = 1;
    }
    return true;
}

bool solospec_sibling_gate_promote(int32_t depth_j, llama_token sibling_teacher,
                                   const std::vector<llama_token> & draft_next, llama_token mask_id,
                                   bool terminal_or_cap, bool input_valid, bool nocredit) {
    if (!input_valid || nocredit || sibling_teacher < 0 || sibling_teacher == mask_id) return false;
    if (terminal_or_cap) return true;
    if (depth_j < 0 || depth_j >= (int32_t) draft_next.size()) return true;
    return draft_next[(size_t) depth_j] != sibling_teacher;
}

bool solospec_onepass_shifted_proposal_vsd(const std::vector<llama_token> & draft_next,
                                           llama_token sibling_teacher, int32_t depth_j,
                                           int32_t V, int32_t D, llama_token mask_id,
                                           std::vector<llama_token> & next) {
    if (V < 2 || D < 2 || depth_j < 1 || depth_j >= V || sibling_teacher < 0 ||
        sibling_teacher == mask_id || mask_id < 0 ||
        (int32_t) draft_next.size() != D) {
        return false;
    }
    next.assign((size_t) V, mask_id);
    next[0] = sibling_teacher;
    for (int32_t t = 1; t < V; ++t) {
        const int32_t idx = depth_j + t;
        if (idx < D) {
            const llama_token tok = draft_next[(size_t) idx];
            if (tok < 0 || tok == mask_id) return false;
            next[(size_t) t] = tok;
        }
    }
    return true;
}

int32_t solospec_draft(solospec_drafter & d, llama_pos n_past, llama_token pending,
                       std::vector<llama_token> & drafts) {
    const int32_t W = d.cfg.width;
    llama_memory_t mem = llama_get_memory(d.ctx);
    double t = now_ms();

    // 1. fork: share the attention prefix but keep draft rows off seq 0.
    llama_memory_seq_rm(mem, d.cfg.seq_draft, -1, -1);                   // whole-seq removal never fails
    llama_memory_seq_cp(mem, d.cfg.seq_main, d.cfg.seq_draft, -1, -1);
    double t1 = now_ms(); d.ms.fork += t1 - t; t = t1;

    // 2. LoRA on, bidirectional block. Both calls only set flags; the adapter change makes the next
    //    llama_process run sched_reserve() (llama-context.cpp:1798, 2299).
    float scale = d.cfg.draft_scale;
    llama_set_adapters_lora(d.ctx, &d.adapter, 1, &scale);
    llama_set_causal_attn(d.ctx, false);
    t1 = now_ms(); d.ms.lora_on += t1 - t; t = t1;

    // 3. rows: [pending, carry..., MASK...]; outputs on rows 1..W-1
    llama_batch_ext_clear(d.batch);
    bool ok = true;
    for (int32_t r = 0; r < W && ok; ++r) {
        int32_t idx;
        const size_t ci = (size_t) (r - 1);
        if (r == 0) {
            idx = llama_batch_ext_add_token(d.batch, d.cfg.seq_draft, pending);
        } else if (r >= 1 && ci < d.carry_ids.size() && d.cfg.carry_k == 1) {
            idx = llama_batch_ext_add_token(d.batch, d.cfg.seq_draft, d.carry_ids[ci][0]);  // hard top-1
        } else if (r >= 1 && ci < d.carry_ids.size() && d.cfg.carry_k >= 2) {
            ok = solospec_soft_row(d, d.carry_ids[ci], d.carry_logits[ci], d.emb_mix.data());
            const llama_embd e = { d.emb_mix.data(), 1, (size_t) d.n_embd };
            idx = ok ? llama_batch_ext_add_embd(d.batch, d.cfg.seq_draft, e) : -2;           // soft top-k
        } else if (!d.mask_embd.empty()) {
            const llama_embd e = {d.mask_embd.data(), 1, (size_t) d.n_embd};
            idx = llama_batch_ext_add_embd(d.batch, d.cfg.seq_draft, e);
        } else {
            idx = llama_batch_ext_add_token(d.batch, d.cfg.seq_draft, d.cfg.mask_id);
        }
        ok = ok && idx == r && set_row_pos(d.batch, idx, n_past + r)
                && llama_batch_ext_set_output_logits(d.batch, idx, r >= 1);
    }
    t1 = now_ms(); d.ms.build += t1 - t; t = t1;

    int32_t rc = ok ? llama_process(d.ctx, LLAMA_PROCESS_TYPE_DECODE, d.batch) : -100;
    t1 = now_ms(); d.ms.decode += t1 - t; t = t1;

    // 4. drafts: row r predicts slot r; MASK suppressed (reference_np.py draft(): q[:, mask] = -inf)
    drafts.clear();
    if (rc == 0) {
        for (int32_t r = 1; r < W; ++r) {
            if (d.draft_sampler) {
                const auto best = llama_get_sampled_token_ith(d.ctx, r);
                if (best < 0 || best >= d.n_vocab || best == d.cfg.mask_id ||
                    llama_get_sampled_logits_count_ith(d.ctx, r) != 0) { rc = -100; break; }
                drafts.push_back(best);
                continue;
            }
            const float * lg = llama_get_logits_ith(d.ctx, r);
            if (!lg) { rc = -100; break; }
            llama_token best = -1;
            float bv = -INFINITY;
            for (llama_token v = 0; v < d.n_vocab; ++v) {
                if (v != d.cfg.mask_id && lg[v] > bv) { bv = lg[v]; best = v; }
            }
            drafts.push_back(best);
        }
    }
    t1 = now_ms(); d.ms.read += t1 - t; t = t1;

    // 5. unfork and restore the verify configuration, also on failure
    llama_memory_seq_rm(mem, d.cfg.seq_draft, -1, -1);
    t1 = now_ms(); d.ms.unfork += t1 - t; t = t1;
    llama_set_adapters_lora(d.ctx, nullptr, 0, nullptr);
    llama_set_causal_attn(d.ctx, true);
    t1 = now_ms(); d.ms.lora_off += t1 - t;
    d.ms.calls += 1;
    return rc;
}

// ---- One-pass packed rounds (P5) -------------------------------------------------

int32_t solospec_onepass_rows_vd(int32_t V, int32_t D, bool drop_p_prime) {
    if (V < 2 || D < 2) return -1;
    return V + D + (drop_p_prime ? 0 : 1);
}

int32_t solospec_onepass_lora_row_start_vd(int32_t V, int32_t D, bool drop_p_prime) {
    if (V < 2 || D < 2) return -1;
    return V + (drop_p_prime ? 0 : 1);
}

bool solospec_onepass_initial_vd(llama_token pending, int32_t V, int32_t D, llama_token mask_id,
                                 std::vector<llama_token> & proposal) {
    if (V < 2 || D < 2 || pending < 0 || mask_id < 0 || pending == mask_id) return false;
    proposal.assign((size_t) V, mask_id);
    proposal[0] = pending;
    return true;
}

bool solospec_onepass_next_proposal_vd(const std::vector<llama_token> & draft_next,
                                       const std::vector<llama_token> & verify, int32_t kept,
                                       int32_t V, int32_t D, llama_token mask_id,
                                       std::vector<llama_token> & next) {
    if (V < 2 || D < 2 || kept < 1 || kept > V || mask_id < 0) return false;
    if ((int32_t) verify.size() != V || (int32_t) draft_next.size() != D) return false;
    const llama_token bonus = verify[(size_t) kept - 1];
    if (bonus < 0 || bonus == mask_id) return false;
    next.assign((size_t) V, mask_id);
    next[0] = bonus;
    for (int32_t j = 1; j < V; ++j) {
        const int32_t idx = kept + j - 1; // index into draft_next (D slots)
        if (idx < D) {
            const llama_token tok = draft_next[(size_t) idx];
            if (tok < 0 || tok == mask_id) return false;
            next[(size_t) j] = tok;
        }
    }
    return true;
}

int32_t solospec_onepass_rows(int32_t width, bool drop_p_prime) {
    if (width < 3) return -1;
    return solospec_onepass_rows_vd(width, width - 1, drop_p_prime);
}

int32_t solospec_onepass_lora_row_start(int32_t width, bool drop_p_prime) {
    if (width < 3) return -1;
    return solospec_onepass_lora_row_start_vd(width, width - 1, drop_p_prime);
}

bool solospec_onepass_initial(llama_token pending, int32_t width, llama_token mask_id,
                              std::vector<llama_token> & proposal) {
    if (width < 3) return false;
    return solospec_onepass_initial_vd(pending, width, width - 1, mask_id, proposal);
}

bool solospec_onepass_next_proposal(const std::vector<llama_token> & draft_next,
                                    const std::vector<llama_token> & verify, int32_t kept,
                                    int32_t width, llama_token mask_id,
                                    std::vector<llama_token> & next) {
    if (width < 3) return false;
    return solospec_onepass_next_proposal_vd(draft_next, verify, kept, width, width - 1,
                                             mask_id, next);
}

int32_t solospec_onepass_vd(solospec_drafter & d, llama_pos base_pos,
                            const std::vector<llama_token> & proposal, int32_t V, int32_t D,
                            bool drop_p_prime, solospec_onepass_out & out) {
    out.verify.clear();
    out.draft_next.clear();
    if (!d.ctx || !d.batch || !d.adapter) return -100;
    if (V < 2 || D < 2 || V > d.cfg.width || base_pos < 0 ||
        (int32_t) proposal.size() != V || proposal[0] == d.cfg.mask_id) {
        return -100;
    }
    for (llama_token tok : proposal) {
        if (tok < 0 || tok >= d.n_vocab) return -100;
    }
    if (solospec_onepass_rows_vd(V, D, drop_p_prime) > (int32_t) llama_n_ubatch(d.ctx)) {
        return -100;
    }
    const bool suppress_d0 = d.cfg.suppress_d0;
#ifndef LLAMA_SOLOSPEC_ONEPASS_VSD
    if (suppress_d0) return -100; // suppress needs the _vsd P5 setter (S=0 form)
#endif
    double t = now_ms();
    // LoRA on at draft_scale, non-causal packed attention, P5 row-selective LoRA:
    // delta lands only on D rows [row_start:), so V/P' stay bitwise LoRA-free.
    float scale = d.cfg.draft_scale;
    llama_set_adapters_lora(d.ctx, &d.adapter, 1, &scale);
    llama_set_causal_attn(d.ctx, false);
    llama_set_lora_row_start(d.ctx, solospec_onepass_lora_row_start_vd(V, D, drop_p_prime));
    if (suppress_d0) {
#ifdef LLAMA_SOLOSPEC_ONEPASS_VSD
        llama_set_solospec_onepass_vsd(d.ctx, V, 0, D, drop_p_prime, true);
#endif
    } else {
        llama_set_solospec_onepass_vd(d.ctx, V, D, drop_p_prime);
    }
    double t1;

    llama_batch_ext_clear(d.batch);
    bool ok = true;
    for (int32_t r = 0; r < V && ok; ++r) {
        const int32_t idx = llama_batch_ext_add_token(d.batch, d.cfg.seq_main, proposal[(size_t) r]);
        ok = idx == r && set_row_pos(d.batch, idx, base_pos + r) &&
             llama_batch_ext_set_output_logits(d.batch, idx, true);
    }
    int32_t expect = V;
    if (ok && !drop_p_prime) {
        // Isolated P' row: same token/position as V[0], no sampler, logits never read.
        const int32_t idx = llama_batch_ext_add_token(d.batch, d.cfg.seq_pprime, proposal[0]);
        ok = idx == expect && set_row_pos(d.batch, idx, base_pos) &&
             llama_batch_ext_set_output_logits(d.batch, idx, false);
        expect += 1;
    }
    for (int32_t m = 1; m <= D && ok; ++m) {
        const size_t ci = (size_t) (m - 1); // carry slot m feeds D row m-1
        int32_t idx;
        if (ci < d.carry_ids.size() && d.cfg.carry_k == 1 && !d.carry_ids[ci].empty()) {
            idx = llama_batch_ext_add_token(d.batch, d.cfg.seq_draft, d.carry_ids[ci][0]); // hard top-1
        } else if (ci < d.carry_ids.size() && d.cfg.carry_k >= 2 && !d.carry_ids[ci].empty()) {
            ok = solospec_soft_row(d, d.carry_ids[ci], d.carry_logits[ci], d.emb_mix.data());
            const llama_embd e = { d.emb_mix.data(), 1, (size_t) d.n_embd };
            idx = ok ? llama_batch_ext_add_embd(d.batch, d.cfg.seq_draft, e) : -2;          // soft top-k, raw space
        } else if (!d.mask_embd.empty()) {
            const llama_embd e = { d.mask_embd.data(), 1, (size_t) d.n_embd };
            idx = llama_batch_ext_add_embd(d.batch, d.cfg.seq_draft, e);                    // P2 MASK row
        } else {
            idx = llama_batch_ext_add_token(d.batch, d.cfg.seq_draft, d.cfg.mask_id);
        }
        ok = ok && idx == expect + m - 1 && set_row_pos(d.batch, idx, base_pos + m) &&
             llama_batch_ext_set_output_logits(d.batch, idx, !(suppress_d0 && m == 1));
    }
    t1 = now_ms(); d.oms.build += t1 - t; t = t1;

    int32_t rc = ok ? llama_process(d.ctx, LLAMA_PROCESS_TYPE_DECODE, d.batch) : -100;
    t1 = now_ms(); d.oms.decode += t1 - t; t = t1;

    // Always restore: packed controls first, then adapters off and causal on.
    llama_set_lora_row_start(d.ctx, 0);
    if (suppress_d0) {
#ifdef LLAMA_SOLOSPEC_ONEPASS_VSD
        llama_set_solospec_onepass_vsd(d.ctx, 0, 0, 0, false, false);
#endif
    } else {
        llama_set_solospec_onepass_vd(d.ctx, 0, 0, false);
    }
    llama_set_adapters_lora(d.ctx, nullptr, 0, nullptr);
    llama_set_causal_attn(d.ctx, true);
    d.oms.calls += 1;
    if (rc != 0) return rc;

    // Reads use batch-row indices for llama_get_*_ith (output_ids resolves them):
    // V rows 0..V-1, then D rows from V or V+1 (P' has no output). With P4 the
    // seq-0 verify chain and seq-1 draft chain supply the tokens; without it V
    // is plain argmax (MASK allowed) and D is argmax with MASK excluded.
    bool read_ok = true;
    out.verify.assign((size_t) V, LLAMA_TOKEN_NULL);
    out.draft_next.assign((size_t) D, LLAMA_TOKEN_NULL);
    for (int32_t r = 0; r < V && read_ok; ++r) {
        if (d.verify_sampler) {
            const llama_token tok = llama_get_sampled_token_ith(d.ctx, r);
            if (tok < 0 || tok >= d.n_vocab) { read_ok = false; break; }
            out.verify[(size_t) r] = tok; // plain sampled/greedy: MASK is not re-banned here
            continue;
        }
        const float * lg = llama_get_logits_ith(d.ctx, r);
        if (!lg) { read_ok = false; break; }
        llama_token best = 0;
        float bv = lg[0];
        for (llama_token v = 1; v < d.n_vocab; ++v) {
            if (lg[v] > bv) { bv = lg[v]; best = v; }
        }
        out.verify[(size_t) r] = best;
    }
    const int32_t d0 = V + (drop_p_prime ? 0 : 1);
    for (int32_t di = 0; di < D && read_ok; ++di) {
        const int32_t brow = d0 + di;
        if (suppress_d0 && di == 0) {
            out.draft_next[(size_t) di] = LLAMA_TOKEN_NULL; // no LM-head output was requested
            continue;
        }
        if (d.draft_topr_sampler) {
            const float * sampled = llama_get_sampled_logits_ith(d.ctx, brow);
            const llama_token * cand = llama_get_sampled_candidates_ith(d.ctx, brow);
            std::vector<llama_token> ids;
            std::vector<float> vals;
            if (!sampled || !cand ||
                llama_get_sampled_logits_count_ith(d.ctx, brow) != (uint32_t) (d.cfg.draft_top_r + 1) ||
                llama_get_sampled_candidates_count_ith(d.ctx, brow) != (uint32_t) (d.cfg.draft_top_r + 1) ||
                !solospec_top_r_from_candidates(sampled, cand, d.cfg.draft_top_r + 1, d.n_vocab,
                                      d.cfg.mask_id, d.cfg.draft_top_r, ids, vals)) {
                read_ok = false;
                break;
            }
            out.draft_next[(size_t) di] = ids[0]; // derived rank 1, never the sampled id
            continue;
        }
        if (d.draft_sampler) {
            const llama_token tok = llama_get_sampled_token_ith(d.ctx, brow);
            if (tok < 0 || tok >= d.n_vocab || tok == d.cfg.mask_id ||
                llama_get_sampled_logits_count_ith(d.ctx, brow) != 0) { read_ok = false; break; }
            out.draft_next[(size_t) di] = tok; // P4 chain already banned MASK with its bias
            continue;
        }
        const float * lg = llama_get_logits_ith(d.ctx, brow);
        if (!lg) { read_ok = false; break; }
        llama_token best = -1;
        float bv = -INFINITY;
        for (llama_token v = 0; v < d.n_vocab; ++v) {
            if (v != d.cfg.mask_id && lg[v] > bv) { bv = lg[v]; best = v; }
        }
        if (best < 0) { read_ok = false; break; }
        out.draft_next[(size_t) di] = best;
    }
    t1 = now_ms(); d.oms.read += t1 - t;
    if (!read_ok) {
        out.verify.clear();
        out.draft_next.clear();
        return -100;
    }
    return 0;
}

int32_t solospec_onepass(solospec_drafter & d, llama_pos base_pos,
                         const std::vector<llama_token> & proposal, int32_t width, bool drop_p_prime,
                         solospec_onepass_out & out) {
    if (width < 3) { out.verify.clear(); out.draft_next.clear(); return -100; }
    return solospec_onepass_vd(d, base_pos, proposal, width, width - 1, drop_p_prime, out);
}

bool solospec_onepass_commit_vd(solospec_drafter & d, llama_pos base_pos, int32_t kept,
                                int32_t V, int32_t D, bool drop_p_prime) {
    if (!d.ctx || V < 2 || D < 2 || kept < 1 || kept > V || base_pos < 0) return false;
    llama_memory_t mem = llama_get_memory(d.ctx);
    if (!llama_memory_seq_rm(mem, d.cfg.seq_draft, -1, -1)) return false;
    if (!drop_p_prime && !llama_memory_seq_rm(mem, d.cfg.seq_pprime, -1, -1)) return false;
    if (kept < V && !llama_memory_seq_rm(mem, d.cfg.seq_main, base_pos + kept, -1)) return false;
    return true;
}

bool solospec_onepass_commit(solospec_drafter & d, llama_pos base_pos, int32_t kept,
                             int32_t width, bool drop_p_prime) {
    if (width < 3) return false;
    return solospec_onepass_commit_vd(d, base_pos, kept, width, width - 1, drop_p_prime);
}

// ---- Sibling packed rounds -------------------------------------------------

int32_t solospec_onepass_vsd(solospec_drafter & d, llama_pos base_pos,
                             const std::vector<llama_token> & proposal,
                             const std::vector<llama_token> & sibling_tokens,
                             const std::vector<char> & sibling_valid,
                             int32_t V, int32_t S, int32_t D, solospec_onepass_vsd_out & out) {
    auto clear_out = [&]() {
        out.verify.clear();
        out.sibling.clear();
        out.sibling_valid.clear();
        out.draft_next.clear();
        out.draft_topr_ids.clear();
        out.draft_topr_scores.clear();
        out.draft_topr_valid.clear();
    };
    clear_out();
    if (!d.ctx || !d.batch || !d.adapter) return -100;
#ifndef LLAMA_SOLOSPEC_ONEPASS_VSD
    return -100; // sibling rounds need the _vsd P5 setter
#endif
    const bool suppress_d0 = d.cfg.suppress_d0;
    if (S != 0 && S != 3 && S != 4) return -100;
    if (d.cfg.sibling_count != S || !d.cfg.drop_p_prime) return -100; // drop-only layout, cfg topology must match
    if (S > 0 && d.cfg.draft_top_r < 4) return -100;
    if (V < 2 || V > 12 || D < 2 || D > 12 || V > d.cfg.width || base_pos < 0) return -100;
    const int32_t rows = V + S + D; // drop_p_prime only: no P' row
    if (rows > 24 || (V == 2 && S == 4) || rows > (int32_t) llama_n_ubatch(d.ctx)) return -100;
    if ((int32_t) proposal.size() != V || (int32_t) sibling_tokens.size() != S ||
        (int32_t) sibling_valid.size() != S) {
        return -100;
    }
    for (llama_token tok : proposal) {
        if (tok < 0 || tok >= d.n_vocab) return -100;
    }
    if (proposal[0] == d.cfg.mask_id) return -100;
    for (int32_t a = 0; a < S; ++a) {
        if (!sibling_valid[(size_t) a]) continue; // inert slots are fed MASK regardless of the passed token
        const llama_token tok = sibling_tokens[(size_t) a];
        if (tok < 0 || tok >= d.n_vocab || tok == d.cfg.mask_id) return -100;
    }
    if (d.verify_sampler && S > 0 && (int32_t) d.sibling_samplers.size() != S) return -100;

    double t = now_ms();
    float scale = d.cfg.draft_scale;
    llama_set_adapters_lora(d.ctx, &d.adapter, 1, &scale);
    llama_set_causal_attn(d.ctx, false);
    llama_set_lora_row_start(d.ctx, V + S);
#ifdef LLAMA_SOLOSPEC_ONEPASS_VSD
    llama_set_solospec_onepass_vsd(d.ctx, V, S, D, true, suppress_d0);
#endif
    double t1;

    llama_batch_ext_clear(d.batch);
    bool ok = true;
    for (int32_t r = 0; r < V && ok; ++r) {
        const int32_t idx = llama_batch_ext_add_token(d.batch, d.cfg.seq_main, proposal[(size_t) r]);
        ok = idx == r && set_row_pos(d.batch, idx, base_pos + r) &&
             llama_batch_ext_set_output_logits(d.batch, idx, true);
    }
    for (int32_t a = 0; a < S && ok; ++a) {
        const int32_t depth = solospec_sibling_depth(S, a);
        const llama_token tok = sibling_valid[(size_t) a] ? sibling_tokens[(size_t) a] : d.cfg.mask_id;
        const int32_t idx = llama_batch_ext_add_token(d.batch, d.cfg.seq_pprime + a, tok);
        ok = depth >= 1 && idx == V + a && set_row_pos(d.batch, idx, base_pos + depth) &&
             llama_batch_ext_set_output_logits(d.batch, idx, true);
    }
    for (int32_t m = 1; m <= D && ok; ++m) {
        const size_t ci = (size_t) (m - 1);
        int32_t idx;
        if (ci < d.carry_ids.size() && d.cfg.carry_k == 1 && !d.carry_ids[ci].empty()) {
            idx = llama_batch_ext_add_token(d.batch, d.cfg.seq_draft, d.carry_ids[ci][0]);
        } else if (ci < d.carry_ids.size() && d.cfg.carry_k >= 2 && !d.carry_ids[ci].empty()) {
            ok = solospec_soft_row(d, d.carry_ids[ci], d.carry_logits[ci], d.emb_mix.data());
            const llama_embd e = { d.emb_mix.data(), 1, (size_t) d.n_embd };
            idx = ok ? llama_batch_ext_add_embd(d.batch, d.cfg.seq_draft, e) : -2;
        } else if (!d.mask_embd.empty()) {
            const llama_embd e = { d.mask_embd.data(), 1, (size_t) d.n_embd };
            idx = llama_batch_ext_add_embd(d.batch, d.cfg.seq_draft, e);
        } else {
            idx = llama_batch_ext_add_token(d.batch, d.cfg.seq_draft, d.cfg.mask_id);
        }
        ok = ok && idx == V + S + m - 1 && set_row_pos(d.batch, idx, base_pos + m) &&
             llama_batch_ext_set_output_logits(d.batch, idx, !(suppress_d0 && m == 1));
    }
    t1 = now_ms(); d.oms.build += t1 - t; t = t1;

    int32_t rc = ok ? llama_process(d.ctx, LLAMA_PROCESS_TYPE_DECODE, d.batch) : -100;
    t1 = now_ms(); d.oms.decode += t1 - t; t = t1;

    llama_set_lora_row_start(d.ctx, 0);
#ifdef LLAMA_SOLOSPEC_ONEPASS_VSD
    llama_set_solospec_onepass_vsd(d.ctx, 0, 0, 0, false, false);
#endif
    llama_set_adapters_lora(d.ctx, nullptr, 0, nullptr);
    llama_set_causal_attn(d.ctx, true);
    d.oms.calls += 1;
    if (rc != 0) return rc;

    // Packed batch rows: V 0..V-1, S V..V+S-1, D V+S..V+S+D-1 (output_ids
    // resolves the suppressed D0 row, which is never read).
    bool read_ok = true;
    out.verify.assign((size_t) V, LLAMA_TOKEN_NULL);
    out.sibling.assign((size_t) S, LLAMA_TOKEN_NULL);
    out.sibling_valid.assign((size_t) S, 0);
    out.draft_next.assign((size_t) D, LLAMA_TOKEN_NULL);
    out.draft_topr_ids.assign((size_t) D, {});
    out.draft_topr_scores.assign((size_t) D, {});
    out.draft_topr_valid.assign((size_t) D, 0);
    for (int32_t a = 0; a < S; ++a) {
        out.sibling_valid[(size_t) a] = sibling_valid[(size_t) a] ? 1 : 0;
    }
    for (int32_t r = 0; r < V && read_ok; ++r) {
        if (d.verify_sampler) {
            const llama_token tok = llama_get_sampled_token_ith(d.ctx, r);
            if (tok < 0 || tok >= d.n_vocab) { read_ok = false; break; }
            out.verify[(size_t) r] = tok;
            continue;
        }
        const float * lg = llama_get_logits_ith(d.ctx, r);
        if (!lg) { read_ok = false; break; }
        llama_token best = 0;
        float bv = lg[0];
        for (llama_token v = 1; v < d.n_vocab; ++v) {
            if (lg[v] > bv) { bv = lg[v]; best = v; }
        }
        out.verify[(size_t) r] = best;
    }
    for (int32_t a = 0; a < S && read_ok; ++a) {
        if (!sibling_valid[(size_t) a]) continue; // sibling[a] stays LLAMA_TOKEN_NULL
        const int32_t brow = V + a;
        if (a < (int32_t) d.sibling_samplers.size() && d.sibling_samplers[(size_t) a]) {
            const llama_token tok = llama_get_sampled_token_ith(d.ctx, brow);
            if (tok < 0 || tok >= d.n_vocab) { read_ok = false; break; }
            out.sibling[(size_t) a] = tok;
            continue;
        }
        if (d.verify_sampler) { read_ok = false; break; } // P4 on but no sibling chain bound
        const float * lg = llama_get_logits_ith(d.ctx, brow);
        if (!lg) { read_ok = false; break; }
        llama_token best = 0;
        float bv = lg[0];
        for (llama_token v = 1; v < d.n_vocab; ++v) {
            if (lg[v] > bv) { bv = lg[v]; best = v; }
        }
        out.sibling[(size_t) a] = best;
    }
    for (int32_t di = 0; di < D && read_ok; ++di) {
        const int32_t brow = V + S + di;
        if (suppress_d0 && di == 0) {
            out.draft_next[(size_t) di] = LLAMA_TOKEN_NULL;
            continue;
        }
        if (d.draft_topr_sampler) {
            const float * sampled = llama_get_sampled_logits_ith(d.ctx, brow);
            const llama_token * cand = llama_get_sampled_candidates_ith(d.ctx, brow);
            if (!sampled || !cand ||
                llama_get_sampled_logits_count_ith(d.ctx, brow) != (uint32_t) (d.cfg.draft_top_r + 1) ||
                llama_get_sampled_candidates_count_ith(d.ctx, brow) != (uint32_t) (d.cfg.draft_top_r + 1) ||
                !solospec_top_r_from_candidates(sampled, cand, d.cfg.draft_top_r + 1, d.n_vocab,
                                      d.cfg.mask_id, d.cfg.draft_top_r,
                                      out.draft_topr_ids[(size_t) di],
                                      out.draft_topr_scores[(size_t) di])) {
                read_ok = false;
                break;
            }
            out.draft_next[(size_t) di] = out.draft_topr_ids[(size_t) di][0];
            out.draft_topr_valid[(size_t) di] = 1;
            continue;
        }
        if (d.draft_sampler) {
            const llama_token tok = llama_get_sampled_token_ith(d.ctx, brow);
            if (tok < 0 || tok >= d.n_vocab || tok == d.cfg.mask_id ||
                llama_get_sampled_logits_count_ith(d.ctx, brow) != 0) {
                read_ok = false;
                break;
            }
            out.draft_next[(size_t) di] = tok;
            continue;
        }
        const float * lg = llama_get_logits_ith(d.ctx, brow);
        if (!lg) { read_ok = false; break; }
        if (d.cfg.draft_top_r > 0) {
            solospec_topk(lg, d.n_vocab, d.cfg.mask_id, d.cfg.draft_top_r,
                          out.draft_topr_ids[(size_t) di], out.draft_topr_scores[(size_t) di]);
            if (out.draft_topr_ids[(size_t) di].empty()) { read_ok = false; break; }
            out.draft_next[(size_t) di] = out.draft_topr_ids[(size_t) di][0];
            out.draft_topr_valid[(size_t) di] = 1;
            continue;
        }
        llama_token best = -1;
        float bv = -INFINITY;
        for (llama_token v = 0; v < d.n_vocab; ++v) {
            if (v != d.cfg.mask_id && lg[v] > bv) { bv = lg[v]; best = v; }
        }
        if (best < 0) { read_ok = false; break; }
        out.draft_next[(size_t) di] = best;
    }
    t1 = now_ms(); d.oms.read += t1 - t;
    if (!read_ok) {
        clear_out();
        return -100;
    }
    return 0;
}

bool solospec_onepass_commit_vsd(solospec_drafter & d, llama_pos base_pos, int32_t kept,
                                 int32_t V, int32_t S, int32_t D, bool drop_p_prime,
                                 int32_t side_index) {
    if (!d.ctx || V < 2 || D < 2 || kept < 1 || kept > V || base_pos < 0) return false;
    if (S == 0) {
        if (side_index != -1) return false;
        return solospec_onepass_commit_vd(d, base_pos, kept, V, D, drop_p_prime);
    }
    if ((S != 3 && S != 4) || !drop_p_prime ||
        solospec_onepass_rows_vsd(V, S, D, drop_p_prime) < 0) {
        return false;
    }
    llama_memory_t mem = llama_get_memory(d.ctx);
    if (side_index == -1) {
        if (kept < V && !llama_memory_seq_rm(mem, d.cfg.seq_main, base_pos + kept, -1)) return false;
        llama_memory_seq_keep(mem, d.cfg.seq_main);
        return true;
    }
    if (side_index >= S) return false;
    const int32_t j = solospec_sibling_depth(S, side_index);
    if (j < 1 || kept != j + 1) return false;
    // Drop the wrong V[j..] from seq 0, adopt the sibling cell as seq 0 at
    // the same position, then keep only seq 0 (never keep the side seq: it
    // has no prefix). seq_keep also drops D and every other sibling cell.
    if (!llama_memory_seq_rm(mem, d.cfg.seq_main, base_pos + j, -1)) return false;
    llama_memory_seq_cp(mem, d.cfg.seq_pprime + side_index, d.cfg.seq_main, base_pos + j, base_pos + j + 1);
    llama_memory_seq_keep(mem, d.cfg.seq_main);
    if (llama_memory_seq_pos_max(mem, d.cfg.seq_main) != base_pos+j) return false;
    for (int i = 1; i < 2+S; ++i) {
        if (llama_memory_seq_pos_max(mem, i) != -1) return false;
    }
    return true;
}
