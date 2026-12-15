add_executable(miter_tests
    test_smoke.cpp
    test_quantizer.cpp
    test_axis_binner.cpp
    test_cat_encoder.cpp
    test_dataset.cpp
    test_histogram.cpp
    test_booster.cpp
    test_oblique.cpp
    test_categorical.cpp
    test_determinism.cpp
    test_options.cpp
    test_symmetric_tree.cpp
    test_multiclass.cpp
    test_shared_rounds.cpp
    test_ctr.cpp
    test_lignum_export.cpp
    test_oblivious.cpp
    test_exp_step.cpp
    test_exp_keyed.cpp
    test_exp_mcr6.cpp
    test_exp_switches.cpp
    test_exp_u2b.cpp
    test_exp_noise.cpp
    test_exp_a1sf.cpp
    test_exp_brd.cpp
    test_exp_obl.cpp
    test_det_math.cpp
    test_exp_brd_core.cpp
    test_exp_obl_faith.cpp
    test_exp_pair.cpp
    test_brd_speed.cpp
    test_exp_regfaith.cpp
    test_exp_cat.cpp
    test_exp_sb.cpp
    test_exp_deff.cpp
    test_exp_paircat.cpp
)

target_include_directories(miter_tests PRIVATE
    "${CMAKE_SOURCE_DIR}/src"
)

target_link_libraries(miter_tests PRIVATE
    miter
    lignum
    GTest::gtest_main
)

if(MSVC)
    target_compile_options(miter_tests PRIVATE /fp:precise /W4)
    if(MITER_WARNINGS_AS_ERRORS)
        target_compile_options(miter_tests PRIVATE /WX)
    endif()
else()
    target_compile_options(miter_tests PRIVATE -ffp-contract=off -fno-math-errno)
    if(MITER_WARNINGS_AS_ERRORS)
        target_compile_options(miter_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
endif()

miter_apply_sanitizers(miter_tests)

include(GoogleTest)
gtest_discover_tests(miter_tests)
