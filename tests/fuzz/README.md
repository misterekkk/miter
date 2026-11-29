# Fuzzing

`fuzz_model_json.cpp` is a [libFuzzer](https://llvm.org/docs/LibFuzzer.html) target for miter's
model files (the JSON that `save_model` and pickling write), built with AddressSanitizer and
UndefinedBehaviorSanitizer. libFuzzer mutates model files guided by the code they reach. Every
input must be rejected or load and predict safely, and a loaded model must stay consistent:

- written as JSON again, it loads and predicts the same, bit for bit;
- when lignum takes it, lignum's binned and direct kernels predict what miter's evaluator predicts,
  also after a round trip through lignum's `.bin`.

It follows lignum's `tests/fuzz/fuzz_load.cpp`. `.github/workflows/fuzz.yml` runs it on every push
that touches the model code and every night.

```bash
# Clang with libFuzzer: on Linux the distribution's clang (+ libclang-rt-dev), on macOS Homebrew's
# LLVM (Apple Clang has no libFuzzer).
cmake -S . -B build-fuzz -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DMITER_SANITIZE=ON "-DMITER_SANITIZERS=address,undefined,fuzzer-no-link" -DMITER_BUILD_FUZZERS=ON
cmake --build build-fuzz --parallel --target fuzz_model_json
python tests/fuzz/make_corpus.py seeds           # small models of every kind (needs miter installed)

mkdir -p corpus && cp seeds/* tests/fuzz/regressions/* corpus/
ASAN_OPTIONS=detect_leaks=0 ./build-fuzz/tests/fuzz/fuzz_model_json corpus -max_total_time=600 -timeout=10 -rss_limit_mb=2048
```

On macOS add `detect_container_overflow=0` to `ASAN_OPTIONS`. Without it, libFuzzer's own corpus
reader trips a false container-overflow report.

A crash writes the input to `crash-<hash>` (in CI, the `fuzz-crashes` artifact). To reproduce it,
pass the file instead of the corpus folder. Then add a test with the smallest change that still
fails to `tests/python/test_model_json_validation.py`. libFuzzer's `-minimize_crash=1` shrinks the
input.

Inputs that crashed once are kept in `regressions/`. CI adds them to the corpus, so they are checked
on every run.

Found by the first runs (2026-11-29), all now rejected at load (`model_from_json`):

- tree nodes whose children came before them or were shared, so a node could be its own descendant
  and prediction never ended (6 timeouts);
- a linear quantizer with `scale` 0, which turned infinite inputs into NaN codes (undefined
  behaviour when cast to `uint16`), so miter and lignum predicted differently;
- integers outside int64 (such as `1e100`), whose cast was undefined behaviour;
- axis or oblique splits on a feature marked categorical, which miter and lignum read differently;
- a `ctr_threshold` beyond float's range, which became `inf` and was written back as `inf`, which
  is not JSON;
- `random_state` -1, which became 2^64 - 1 and could not be read again.

CTR tables are checked as lignum checks them: a power-of-two size, a matching mask, an empty slot
(the lookup probes until it finds one) and slot entries within `values`.
