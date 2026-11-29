# libFuzzer target for miter's model files (tests/fuzz/README.md). Needs Clang with libFuzzer (not
# Apple Clang: e.g. Homebrew's LLVM on macOS); miter and lignum are built with MITER_SANITIZE and
# fuzzer-no-link (MITER_SANITIZERS), so libFuzzer sees their coverage.
add_executable(fuzz_model_json fuzz_model_json.cpp)
target_include_directories(fuzz_model_json PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_options(fuzz_model_json PRIVATE -fsanitize=fuzzer -ffp-contract=off)
target_link_options(fuzz_model_json PRIVATE -fsanitize=fuzzer)
target_link_libraries(fuzz_model_json PRIVATE miter lignum)
miter_apply_sanitizers(fuzz_model_json)
