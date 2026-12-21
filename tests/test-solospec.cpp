#include "../src/llama-graph.h"
#include "ggml-cpu.h"
#include "speculative.h"

#include <climits>
#include <stdexcept>

static void check(bool result) {
    if (!result) {
        throw std::runtime_error("SoloSpec regression");
    }
}

static void test_selection() {
    ggml_context_ptr ctx(ggml_init({ 2*1024*1024, nullptr, false }));
    const llama_solo_layout layout{2, nullptr, false, 1};
    auto * logits = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, layout.rows());
    ggml_set_f32(logits, 0.0f);
    // Four verifier/anchor rows, then four candidates. Column 1 is the mask.
    const float rows[][4] = { {4,9,2,1}, {0,9,2,5}, {0,9,5,5}, {0,INFINITY,7,3} };
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            ggml_set_f32_1d(logits, (4+i)*4+j, rows[i][j]);
        }
    }
    const auto out = llm_solo_select(ctx.get(), logits, layout);
    auto * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out.ids);
    check(ggml_graph_compute_with_ctx(ctx.get(), gf, 1) == GGML_STATUS_SUCCESS);
    check(ggml_nelements(out.ids) == 4 && ggml_nelements(out.sums) == 4);
    check(ggml_get_i32_1d(out.ids, 0) == 0 && ggml_get_i32_1d(out.ids, 1) == 3);
    const int tied = ggml_get_i32_1d(out.ids, 2);
    check(tied == 2 || tied == 3);
    check(ggml_get_f32_1d(out.sums, 0) == 16 && !std::isfinite(ggml_get_f32_1d(out.sums, 3)));
}

int main() {
    test_selection();
    for (int d : { INT_MIN, -1, 0, 65536, INT_MAX }) {
        check(!llama_solo_layout::valid(d));
    }
    for (int d = 1; d <= 16; ++d) {
        llama_solo_layout draft{d, nullptr, true};
        check(draft.rows() == d+1);
        for (int i = 0; i <= d; ++i) {
            check(draft.logical(i) == i && draft.visible(i, d, 0));
            check(!draft.visible(i, i-2048, 2048));
        }
        llama_solo_layout layout{d, nullptr};
        check(layout.valid(d));
        check(layout.rows() == 3*d+2);
        for (int q = 0; q < layout.rows(); ++q) {
            const int pos = q <= d ? q : q-d;
            check(layout.logical(q) == pos);
            for (int k = -2050; k < layout.rows(); ++k) {
                const bool allowed = q > d || k <= q;
                check(layout.visible(q, k, 0) == allowed);
                check(layout.visible(q, k, 2048) == (allowed && (k > d ? k-d : k) > pos-2048));
            }
        }
        // Every possible accepted length must leave d usable draft logits.
        for (int a = 0; a <= d; ++a) {
            check(d+2+a > d && d+2+a+d-1 < layout.rows());
        }
    }
    common_params_speculative p;
    p.draft.mparams.path = "draft.gguf";
    check(p.has_dft());
    p.types = common_speculative_types_from_names({"solospec"});
    check(!p.has_dft());
    p.draft.n_max = 12;
    check(p.solo_rows() == 38);
    p.solo_two_pass = true;
    check(p.solo_rows() == 13);
    p.draft.n_max = INT_MAX;
    check(p.solo_rows() == 0);
    p.draft.n_max = 5;
    check(p.use_solo() && common_speculative_n_max(&p) == 5);
    check(common_speculative_type_to_str(p.types.back()) == "solospec");
    for (int n : { 1, 2 }) {
        bool rejected = false;
        try {
            common_speculative_free(common_speculative_init(p, n));
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected);
    }
}
