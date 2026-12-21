# Glimmer SoloSpec integration

This branch ports the fast P1–P5 stack from [Oneiron](https://huggingface.co/oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-GGUF) for b13171 to 5dc06f6. It preserves CUDA strided argmax, adds the reduction header and registers both speculative drivers. The fast P5 patch has SHA-256 `777636db4306813afca12bb544d3aad7f5dbffd0d591499ce9548d756f99d7e5`. See LICENSE and NOTICE here for Oneiron contributions.

- Use `--spec-type solospec` for the server path with GPU draft selection and eligible greedy verification.
- Oneiron’s `draft-solospec` driver targets llama-speculative-simple. The asymmetric 8+12+4 layout uses their separate native runner. Neither driver calls the other. CUDA rank-64 dispatch and Q8 scratch reuse apply to eligible shapes in either path.

For the native runner on Linux, set RUNNER to the matching downloaded Oneiron package. Build shared libraries from this checkout first. From the repository root, link against that build without applying the Oneiron patches a second time.

```sh
b="$PWD/build/bin"
c++ -std=c++17 -O2 -fPIC -shared -Icommon -Iinclude -Iggml/include -Isrc \
    "$RUNNER/native/trio_muse.cpp" common/solospec_spec.cpp \
    -L"$b" -lllama -lggml -lggml-base -Wl,-z,defs,--disable-new-dtags,-rpath,"$b" \
    -o build/native4090.so
```

Pass the absolute path to this build directory as `build_dir` to Oneiron’s Python Engine. Rebuild all clients against this branch's headers because the sampler parameters changed.
