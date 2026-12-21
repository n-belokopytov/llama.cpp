// SPDX-License-Identifier: Apache-2.0
// SoloSpec self-speculative drafting on llama.cpp b13171.
//
// One model, one context, one LoRA. Two-pass cycles use the same weights:
//   draft  : the block [pending, x_1 .. x_{W-1}] on a forked sequence, LoRA at draft_scale,
//            bidirectional attention (llama_set_causal_attn(ctx, false)); x_r is MASK, or the
//            carry from the previous verify (hard top-1 token or soft top-k embedding).
//            Row r >= 1 predicts its own slot; argmax with MASK excluded gives W-1 drafts.
//   verify : the block [pending, d_1 .. d_{W-1}] on the main sequence, no LoRA, causal
//            (done by the caller in native/trio_muse.cpp).
//
// One-pass (P5, cfg.onepass): the same weights in a single packed process() -
// [V seq 0 causal LoRA-OFF, (P' seq 2), D seq 1 LoRA-ON] - via
// llama_set_solospec_onepass_vd (or the symmetric llama_set_solospec_onepass,
// which sets D=W-1) + llama_set_lora_row_start (= V + !drop). See the
// solospec_onepass_vd contract below. cfg.width is V for a packed round and
// cfg.draft_width is D (0 resolves to the symmetric default width-1).
//
// Sibling packed rounds (cfg.sibling_count S = 3 or 4, drop_p_prime only):
//   [V seq 0 causal LoRA OFF, S seqs 2..2+S-1 LoRA OFF single rows at their
//    fixed depths, D seq 1 LoRA ON] via llama_set_solospec_onepass_vsd, with
//    the fixed menus in solospec_sibling_menu. cfg.suppress_d0 omits the
//    first D row's LM-head output (hidden/KV kept; draft_next[0] is the
//    LLAMA_TOKEN_NULL sentinel). See solospec_onepass_vsd below.
//
// Context requirements (checked by solospec_check):
//   n_seq_max >= 2, kv_unified = true (seq_cp is then metadata only, llama-kv-cache.cpp:494-534),
//   n_ubatch > W for two-pass. For packed decoding use n_seq_max >= 3
//   (>= 2+S for sibling rounds), n_ubatch >= V+D+!drop (V+S+D for sibling
//   rounds, <= 24) and swa_full=true to preserve the rejection margin.
#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

struct solospec_config {
    int32_t      width       = 16;               // W: block rows; one draft pass proposes W-1 tokens
    llama_token  mask_id     = LLAMA_TOKEN_NULL; // Muse-Glimmer 1.5: 201818 (<|reserved_special_token_1818|>)
    int32_t      carry_k     = 4;                // 0: MASK rows, 1: hard top-1 token, >= 2: soft top-k embedding
    float        draft_scale = 1.0f;             // adapter scale in the draft pass (effective = scale*alpha/rank)
    llama_seq_id seq_main    = 0;
    llama_seq_id seq_draft   = 1;
    // One-pass (P5) only. The packed layout hardwires V=seq 0, D=seq 1, P'=seq 2
    // (llama_set_solospec_onepass_vd); solospec_check enforces it when onepass is set.
    bool         onepass      = false;           // true: packed [V, (P'), D] rounds
    int32_t      draft_width  = 0;               // onepass only: D draft rows; 0 => width-1 (symmetric)
    bool         drop_p_prime = true;            // onepass only: drop the isolated P' row (V+D rows)
    llama_seq_id seq_pprime   = 2;
    // Sibling / suppress-D0 only (fixed menus, see solospec_sibling_menu).
    // seq_pprime is the first sibling seq (2) when sibling_count > 0; the P'
    // row never coexists with sibling rows (drop only).
    int32_t      sibling_count = 0;             // S: 0 = legacy VD, else 3 or 4
    int32_t      draft_top_r   = 0;             // R: 0 = legacy biased D chain; >0 = unbiased top_k(R+1) D ranks
    bool         suppress_d0   = false;         // omit the first D row's LM-head output (hidden/KV kept)
};

// wall time per phase, summed over draft calls (milliseconds)
struct solospec_draft_ms {
    double fork     = 0; // seq_rm(draft) + seq_cp(main -> draft)
    double lora_on  = 0; // llama_set_adapters_lora(scale) + llama_set_causal_attn(false)
    double build    = 0; // batch rows, carry embeddings
    double decode   = 0; // llama_process: includes the scheduler reserve that the adapter change triggers
    double read     = 0; // logits -> drafts (host argmax)
    double unfork   = 0; // seq_rm(draft)
    double lora_off = 0; // llama_set_adapters_lora(none) + llama_set_causal_attn(true)
    int    calls    = 0;
};

// wall time per phase, summed over one-pass packed calls (milliseconds)
struct solospec_onepass_ms {
    double build  = 0; // batch rows, adapter and carry embeddings
    double decode = 0; // llama_process: includes the scheduler reserve that the adapter change triggers
    double read   = 0; // logits/sampled -> verify + draft_next (host argmax where needed)
    int    calls  = 0;
};

struct solospec_drafter {
    llama_context      * ctx     = nullptr;
    const llama_model  * model   = nullptr;
    llama_adapter_lora * adapter = nullptr;
    solospec_config      cfg;
    int32_t              n_vocab = 0;
    int32_t              n_embd  = 0;     // llama_model_n_embd_inp: width of an input embedding row
    llama_batch_ext    * batch   = nullptr;

    // carry for the next draft: rows 1..n of the block, each with its top-k ids and logits
    std::vector<std::vector<llama_token>> carry_ids;
    std::vector<std::vector<float>>       carry_logits;

    std::vector<float>   emb_rows;        // scratch: k dequantized embedding rows
    std::vector<float>   emb_mix;         // scratch: one mixed row
    std::vector<float>   mask_embd;       // P2: keep one mixed shape even with no carry
    llama_sampler * draft_sampler  = nullptr;
    llama_sampler * verify_sampler = nullptr;
    // P4 sibling mode: unbiased top-R chain on seq_draft (replaces
    // draft_sampler when cfg.draft_top_r > 0) and one unbiased greedy chain
    // per sibling seq [seq_pprime, seq_pprime+S). Empty/null otherwise.
    llama_sampler * draft_topr_sampler = nullptr;
    std::vector<llama_sampler *> sibling_samplers;
    solospec_draft_ms    ms;
    solospec_onepass_ms  oms;
};

bool solospec_enabled(const char * env);
bool solospec_metadata(const llama_model * model, llama_adapter_lora * adapter,
                       solospec_config & cfg, std::string * err);
// Capture [first, end) using the current verify outputs. Fail closed on missing rows.
bool solospec_capture(solospec_drafter & d, int32_t first, int32_t end);
// Asymmetric capture: new D slot m (1..D) reads old verifier row kept+m-1
// strictly while kept+m-1 < V-1 (the last verifier row is never read), so this
// captures rows kept .. min(kept+D, V-1)-1 and leaves the rest MASK. Equivalent
// to solospec_capture(d, kept, min(kept+D, V-1)); never capture(D) as the end.
bool solospec_onepass_capture_vd(solospec_drafter & d, int32_t kept, int32_t V, int32_t D);
// Capture after a sibling round: on a side promotion the carry is cleared
// (no correctly aligned soft slot exists off the wrong main path); otherwise
// identical to solospec_onepass_capture_vd. k=0 clears/returns true either way.
bool solospec_capture_vsd(solospec_drafter & d, int32_t kept, int32_t V, int32_t D, bool side_promoted);

// "" when the context can host SoloSpec with cfg, otherwise the reason. Fail-closed.
std::string solospec_check(llama_context * ctx, const solospec_config & cfg);

// Owns a llama_batch_ext. The adapter is borrowed (it lives as long as the model).
bool solospec_init(solospec_drafter & d, llama_context * ctx, llama_adapter_lora * adapter,
                   const solospec_config & cfg, std::string * err);
void solospec_free(solospec_drafter & d);

// top-k of one logits row, MASK excluded, ties broken by the lower token id (numpy stable argsort)
bool solospec_top_r_from_candidates(const float * scores, const llama_token * tokens, int32_t count,
                           int32_t n_vocab, llama_token mask_id, int32_t R,
                           std::vector<llama_token> & ids, std::vector<float> & vals);

void solospec_topk(const float * logits, int32_t n_vocab, llama_token mask_id, int32_t k,
                   std::vector<llama_token> & ids, std::vector<float> & vals);

// sum_j softmax(vals)_j * E[ids_j]; E rows come from llama_model_get_tok_embd_rows
bool solospec_soft_row(solospec_drafter & d, const std::vector<llama_token> & ids,
                       const std::vector<float> & vals, float * out);

// carry = verify logits rows c .. W-2 (reference_np.py chain_greedy: carry = vlog[c:-1])
void solospec_set_carry(solospec_drafter & d, const std::vector<const float *> & rows);
void solospec_clear_carry(solospec_drafter & d);

// One draft pass. n_past = position of `pending` (the first row). On success fills W-1 drafts and
// returns 0; otherwise the llama_process code, or -100 when a memory/batch call refused.
// The main sequence is left exactly as it was; the adapter is off and attention causal on return.
int32_t solospec_draft(solospec_drafter & d, llama_pos n_past, llama_token pending,
                       std::vector<llama_token> & drafts);

// ---- One-pass packed rounds (P5): [V seq0, (P' seq2), D seq1] in one process() ----
// Contract (rollout.packed_block + next_chain, generalized to asymmetric V/D):
// V is causal LoRA-OFF at logical offsets 0..V-1; P' (when kept) is the isolated
// proposal[0] row at offset 0, output=false, never read; D rows are the carry
// slots 1..D at offsets 1..D, bidirectional (prefix + all V + all D), LoRA ON ONLY
// on D (llama_set_lora_row_start = V + !drop). Logical positions repeat: V and P'
// at base.., D at base+1... SWA-2048 in the P5 mask is on logical positions,
// never packed indices. The symmetric forms below are the V=W, D=W-1 case and
// keep their exact old signatures and old width>=3 gate; the _vd forms require
// only V>=2 and D>=2.

// Packed row count V+D (drop) or V+D+1, or -1 when V<2 or D<2.
int32_t solospec_onepass_rows_vd(int32_t V, int32_t D, bool drop_p_prime);
// First LoRA row in the packed batch: V (drop) or V+1, or -1 when V<2 or D<2.
int32_t solospec_onepass_lora_row_start_vd(int32_t V, int32_t D, bool drop_p_prime);
// proposal = [pending, MASK, ...] (V entries; D is validated but not sized by it).
// False on bad V/D/pending/MASK.
bool solospec_onepass_initial_vd(llama_token pending, int32_t V, int32_t D, llama_token mask_id,
                                 std::vector<llama_token> & proposal);
// next[0] = verify[kept-1] (the bonus); next[j] = draft_next[kept+j-1] for
// 1 <= j < V while kept+j-1 < D, else MASK. draft_next is the D-only
// argmax-no-MASK vector (size D), verify size V. False unless 1 <= kept <= V
// and both vectors have the exact sizes.
bool solospec_onepass_next_proposal_vd(const std::vector<llama_token> & draft_next,
                                       const std::vector<llama_token> & verify, int32_t kept,
                                       int32_t V, int32_t D, llama_token mask_id,
                                       std::vector<llama_token> & next);

// Packed row count 2W-1 (drop) or 2W, or -1 when width < 3 (old symmetric gate).
int32_t solospec_onepass_rows(int32_t width, bool drop_p_prime);
// First LoRA row in the packed batch: W (drop) or W+1, or -1 when width < 3.
int32_t solospec_onepass_lora_row_start(int32_t width, bool drop_p_prime);
// proposal = [pending, MASK, ...] (width entries). False on bad width/pending/MASK.
bool solospec_onepass_initial(llama_token pending, int32_t width, llama_token mask_id,
                              std::vector<llama_token> & proposal);
// next[0] = verify[kept-1] (the bonus); next[m] = draft_next[kept+m-1] for kept+m < width,
// else MASK. draft_next is the D-only argmax-no-MASK vector (size width-1), verify size width.
// False unless 1 <= kept <= width and both vectors have the exact sizes.
bool solospec_onepass_next_proposal(const std::vector<llama_token> & draft_next,
                                    const std::vector<llama_token> & verify, int32_t kept,
                                    int32_t width, llama_token mask_id,
                                    std::vector<llama_token> & next);

// ---- Sibling rescue (S fixed menus) and shifted hard-D proposals ----
// S=3 (S3_root): depths [1,1,1] for ranks [2,3,4] at depth 1 (1:2, 1:3, 1:4).
// S=4 (S4): depths [1,1,1,2] for ranks [2,3,4,2] (1:2, 1:3, 1:4, 2:2). Depth j
// is the 0-based proposal slot the sibling alternatives (V[j] is replaced by
// the sibling input on its own seq); rank r is 1-based in the producing D
// row's MASK-discarded top-R list. False/-1 for any other S.
bool solospec_sibling_menu(int32_t S, std::vector<int32_t> & depths, std::vector<int32_t> & ranks);
int32_t solospec_sibling_depth(int32_t S, int32_t a);
int32_t solospec_sibling_rank(int32_t S, int32_t a);
// Packed rows / first LoRA row for [V, (P'), S, D]: S=0 delegates to the _vd
// helpers; S>0 requires drop_p_prime, V,D in [2,12] and V+S+D <= 24 (-1 else).
int32_t solospec_onepass_rows_vsd(int32_t V, int32_t S, int32_t D, bool drop_p_prime);
int32_t solospec_onepass_lora_row_start_vsd(int32_t V, int32_t S, int32_t D, bool drop_p_prime);
// Fill this round's sibling inputs from the PREVIOUS round's D top-R lists:
// slot a (depth j, rank r) reads row di = prev_kept + j - 1 at list index
// r-1. Dead rows, missing/invalid lists, MASK and same-depth duplicates give
// the inert MASK input with valid=false (never promoted). prev_kept < 1 (or
// empty lists, the first round) makes every slot invalid. False only on a
// bad S/mask; outputs are sized S on success.
bool solospec_sibling_fill(const std::vector<std::vector<llama_token>> & prev_topr_ids,
                           const std::vector<char> & prev_topr_valid, int32_t prev_kept,
                           int32_t S, llama_token mask_id,
                           std::vector<llama_token> & sibling_tokens,
                           std::vector<char> & sibling_valid);
// Singleton gate G: promote a matching sibling only when the ordinary path
// would not already emit its teacher next, i.e. y is terminal/cap-ending, or
// depth_j >= D, or current draft_next[depth_j] != y. Never promotes an
// invalid input, a MASK teacher, or anything under nocredit.
bool solospec_sibling_gate_promote(int32_t depth_j, llama_token sibling_teacher,
                                   const std::vector<llama_token> & draft_next, llama_token mask_id,
                                   bool terminal_or_cap, bool input_valid, bool nocredit);
// Shifted hard-D next proposal after promoting sibling a at depth j:
// next[0] = y (the sibling teacher, the new pending); next[t] =
// draft_next[j+t] for t >= 1 while j+t < D, else MASK. False on bad
// sizes/depth or a MASK/NULL token actually read.
bool solospec_onepass_shifted_proposal_vsd(const std::vector<llama_token> & draft_next,
                                           llama_token sibling_teacher, int32_t depth_j,
                                           int32_t V, int32_t D, llama_token mask_id,
                                           std::vector<llama_token> & next);

struct solospec_onepass_out {
    std::vector<llama_token> verify;     // plain argmax / P4 sampled token per V row (MASK allowed)
    std::vector<llama_token> draft_next; // argmax with MASK excluded / P4 draft-sampled token per D row
};

// One packed round at logical base_pos. V/D/drop are explicit per call
// (dynamic V in [2, cfg.width], D>=2 with no cfg.width cap beyond n_ubatch);
// proposal must have V entries. On success returns 0 and fills out
// (verify size V, draft_next size D); otherwise the llama_process code, or -100.
// Sampler paths: with P4, V rows use the seq-0 verify chain and D rows the
// seq-1 MASK-banned draft chain; without it, V is plain argmax and D is
// argmax with MASK excluded. P5 state (onepass, lora_row_start, adapters,
// causal) is always restored on return, and out is cleared on failure. Start
// with empty scratch sequences. After success call solospec_onepass_commit_vd
// exactly once before decoding again. As for a failed llama_process, discard
// the sequence state after a processing error.
int32_t solospec_onepass_vd(solospec_drafter & d, llama_pos base_pos,
                            const std::vector<llama_token> & proposal, int32_t V, int32_t D,
                            bool drop_p_prime, solospec_onepass_out & out);

// Symmetric form of the packed round above: V=width, D=width-1, width>=3.
int32_t solospec_onepass(solospec_drafter & d, llama_pos base_pos,
                         const std::vector<llama_token> & proposal, int32_t width, bool drop_p_prime,
                         solospec_onepass_out & out);

// O(1) commit after caller kept/bonus accounting: drop D scratch (whole seq 1), drop P'
// scratch (whole seq 2, only when !drop), and drop the rejected V tail on seq 0 at
// positions >= base_pos+kept (only when kept < V). False on bad arguments or a
// refused seq_rm. Read outputs (solospec_onepass_capture_vd / out) before the next
// process call.
bool solospec_onepass_commit_vd(solospec_drafter & d, llama_pos base_pos, int32_t kept,
                                int32_t V, int32_t D, bool drop_p_prime);

// Symmetric form of the commit above: V=width, D=width-1, width>=3.
bool solospec_onepass_commit(solospec_drafter & d, llama_pos base_pos, int32_t kept,
                             int32_t width, bool drop_p_prime);

// ---- Sibling packed rounds: [V seq0, S seqs 2..2+S-1, D seq1], drop only ----
struct solospec_onepass_vsd_out {
    std::vector<llama_token> verify;       // plain argmax / P4 sampled token per V row (MASK allowed)
    std::vector<llama_token> sibling;      // teacher after each sibling input (y); LLAMA_TOKEN_NULL if input invalid
    std::vector<char>        sibling_valid; // per-slot input validity used this round
    std::vector<llama_token> draft_next;   // rank-1 MASK-discarded token per D row; LLAMA_TOKEN_NULL at [0] iff suppress_d0
    std::vector<std::vector<llama_token>> draft_topr_ids;    // per D row, sorted score desc then id asc, MASK discarded (empty when suppressed)
    std::vector<std::vector<float>>       draft_topr_scores; // aligned with draft_topr_ids
    std::vector<char>        draft_topr_valid; // per D row: a top-R list was readable (false for suppressed D0 / legacy chains)
};

// One packed sibling round at logical base_pos (drop_p_prime only; the cfg
// sibling_count/draft_top_r/suppress_d0 set at solospec_init must match).
// proposal has V entries, sibling_tokens/sibling_valid have S entries (3 or
// 4; invalid slots are fed MASK regardless of the passed token). On success
// returns 0 and fills out (sizes V/S/D); otherwise -100 with out cleared.
// P5 state is always restored (reset via llama_set_solospec_onepass_vsd with
// zeros). Packed batch rows are [V | S | D]; with P4, D ranks come from the
// compact unbiased top_k(R+1) candidates (never the sampled id), sibling
// teachers from the per-seq unbiased greedy chains, and verify from the
// seq-0 chain; dense (no P4) reads the same rows directly. After success
// call solospec_onepass_commit_vsd (or the caller's equivalent rollback)
// exactly once before decoding again.
int32_t solospec_onepass_vsd(solospec_drafter & d, llama_pos base_pos,
                             const std::vector<llama_token> & proposal,
                             const std::vector<llama_token> & sibling_tokens,
                             const std::vector<char> & sibling_valid,
                             int32_t V, int32_t S, int32_t D, solospec_onepass_vsd_out & out);

// Commit after caller kept accounting. Ordinary (side_index = -1): drop D and
// every sibling scratch seq whole, drop the rejected V tail at >= base+kept
// (when kept < V), and the P' scratch when S=0 and !drop (the _vd commit).
// Side promotion (side_index a, depth j from the menu, kept must be j+1):
// rm(0, base+j, -1); cp(2+a, 0, base+j, base+j+1); seq_keep(0) - never keep
// the side seq, which has no prefix. False on bad arguments or a refused
// seq_rm; read outputs before the next process call.
bool solospec_onepass_commit_vsd(solospec_drafter & d, llama_pos base_pos, int32_t kept,
                                 int32_t V, int32_t S, int32_t D, bool drop_p_prime,
                                 int32_t side_index = -1);
