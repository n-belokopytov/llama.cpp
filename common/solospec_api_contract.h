// SPDX-License-Identifier: Apache-2.0
// Compile-time contract: every llama.cpp symbol the SoloSpec module calls, with the exact
// signature read from llama.cpp tag b13171 (88405c1afe4557e6e90e078650d94d61a3a568aa).
// If the host LLAMA_SRC tree differs, the build stops here with the symbol's name instead of
// compiling against a guessed API. Line numbers are those of b13171's include/llama.h and
// src/llama-ext.h; audit_b13171_solospec.py checks the same declarations by text.
#pragma once

#include "llama.h"
#if __has_include("llama-ext.h")
#    include "llama-ext.h"          // staging API (src/llama-ext.h): llama_model_get_tok_embd_rows
#else
#    include "../src/llama-ext.h"   // built inside the tree (common/), as common/common.cpp includes it
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

#define SOLOSPEC_API_SIG(fn, ...) \
    static_assert(std::is_same<decltype(&fn), __VA_ARGS__>::value, \
                  "llama.cpp API differs from b13171: " #fn)

// model and context (llama.h:540, 564, 569, 562, 596, 600-601, 622)
SOLOSPEC_API_SIG(llama_model_load_from_file, llama_model * (*)(const char *, llama_model_params));
SOLOSPEC_API_SIG(llama_init_from_model,      llama_context * (*)(llama_model *, llama_context_params));
SOLOSPEC_API_SIG(llama_free,                 void (*)(llama_context *));
SOLOSPEC_API_SIG(llama_model_free,           void (*)(llama_model *));
SOLOSPEC_API_SIG(llama_model_get_vocab,      const llama_vocab * (*)(const llama_model *));
SOLOSPEC_API_SIG(llama_model_n_embd,         int32_t (*)(const llama_model *));
SOLOSPEC_API_SIG(llama_model_n_embd_inp,     int32_t (*)(const llama_model *));
SOLOSPEC_API_SIG(llama_vocab_n_tokens,       int32_t (*)(const llama_vocab *));
SOLOSPEC_API_SIG(llama_get_model,            const llama_model * (*)(const llama_context *));
SOLOSPEC_API_SIG(llama_model_meta_val_str,   int32_t (*)(const llama_model *, const char *, char *, size_t));

// LoRA (llama.h:719, 757): scale 0.0f is never inserted into the context's set (llama-context.cpp:1793)
SOLOSPEC_API_SIG(llama_adapter_lora_init,    llama_adapter_lora * (*)(llama_model *, const char *));
SOLOSPEC_API_SIG(llama_adapter_meta_val_str, int32_t (*)(const llama_adapter_lora *, const char *, char *, size_t));
SOLOSPEC_API_SIG(llama_set_adapters_lora,    int32_t (*)(llama_context *, llama_adapter_lora **, size_t, float *));

// attention mask (llama.h:1133): only cparams.causal_attn changes, no reserve (llama-context.cpp:1714-1720)
SOLOSPEC_API_SIG(llama_set_causal_attn,      void (*)(llama_context *, bool));
SOLOSPEC_API_SIG(llama_set_lora_row_start,    void (*)(llama_context *, int32_t));
SOLOSPEC_API_SIG(llama_set_solospec_onepass,  void (*)(llama_context *, int32_t, bool));
SOLOSPEC_API_SIG(llama_set_solospec_onepass_vd, void (*)(llama_context *, int32_t, int32_t, bool));
SOLOSPEC_API_SIG(llama_get_causal_attn,      bool (*)(const llama_context *));

// memory (llama.h:590, 593, 783, 792, 801, 844)
SOLOSPEC_API_SIG(llama_n_rs_seq,             uint32_t (*)(const llama_context *));
SOLOSPEC_API_SIG(llama_get_memory,           llama_memory_t (*)(const llama_context *));
SOLOSPEC_API_SIG(llama_memory_clear,         void (*)(llama_memory_t, bool));
SOLOSPEC_API_SIG(llama_memory_seq_rm,        bool (*)(llama_memory_t, llama_seq_id, llama_pos, llama_pos));
SOLOSPEC_API_SIG(llama_memory_seq_cp,        void (*)(llama_memory_t, llama_seq_id, llama_seq_id, llama_pos, llama_pos));
SOLOSPEC_API_SIG(llama_memory_seq_pos_max,   llama_pos (*)(llama_memory_t, llama_seq_id));

// extended batch API (llama.h:1026-1114); llama_batch / llama_decode are deprecated in b13171
SOLOSPEC_API_SIG(llama_batch_ext_init,       llama_batch_ext * (*)(llama_context *));
SOLOSPEC_API_SIG(llama_batch_ext_free,       void (*)(llama_batch_ext *));
SOLOSPEC_API_SIG(llama_batch_ext_clear,      void (*)(llama_batch_ext *));
SOLOSPEC_API_SIG(llama_batch_ext_add_token,  int32_t (*)(llama_batch_ext *, llama_seq_id, llama_token));
SOLOSPEC_API_SIG(llama_batch_ext_add_embd,   int32_t (*)(llama_batch_ext *, llama_seq_id, llama_embd));
SOLOSPEC_API_SIG(llama_batch_ext_set_pos,    bool (*)(llama_batch_ext *, int32_t, const llama_pos *));
SOLOSPEC_API_SIG(llama_batch_ext_set_output_logits, bool (*)(llama_batch_ext *, int32_t, bool));
SOLOSPEC_API_SIG(llama_process,              int32_t (*)(llama_context *, llama_process_type, llama_batch_ext *));
SOLOSPEC_API_SIG(llama_get_logits_ith,       float * (*)(llama_context *, int32_t));

// staging API (src/llama-ext.h): dequantized token-embedding rows, the same table the graph reads
SOLOSPEC_API_SIG(llama_model_get_tok_embd_rows, uint32_t (*)(const llama_model *, const llama_token *, uint32_t, float *));

// struct fields the module sets (llama.h:376-426)
static_assert(std::is_same<decltype(llama_context_params::n_rs_seq),   uint32_t>::value, "n_rs_seq missing");
static_assert(std::is_same<decltype(llama_context_params::kv_unified), bool>::value,     "kv_unified missing");
static_assert(std::is_same<decltype(llama_context_params::n_seq_max),  uint32_t>::value, "n_seq_max missing");
static_assert(std::is_same<decltype(llama_context_params::n_ubatch),   uint32_t>::value, "n_ubatch missing");
static_assert(std::is_same<decltype(llama_embd::data),   const float *>::value, "llama_embd.data");
static_assert(std::is_same<decltype(llama_embd::n_rows), size_t>::value,        "llama_embd.n_rows");
static_assert(std::is_same<decltype(llama_embd::n_embd), size_t>::value,        "llama_embd.n_embd");
static_assert(LLAMA_PROCESS_TYPE_DECODE != LLAMA_PROCESS_TYPE_ENCODE, "llama_process_type");

#ifdef LLAMA_SOLOSPEC_ONEPASS_VSD
SOLOSPEC_API_SIG(llama_memory_seq_keep, void (*)(llama_memory_t, llama_seq_id));
SOLOSPEC_API_SIG(llama_set_solospec_onepass_vsd, void (*)(llama_context *, int32_t, int32_t, int32_t, bool, bool));
#endif
#undef SOLOSPEC_API_SIG
