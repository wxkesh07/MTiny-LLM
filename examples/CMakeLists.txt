cmake_minimum_required(VERSION 3.20)

if(BUILD_EXAMPLES)
    add_executable(mtiny-simple
        simple_inference.cpp
    )

    target_link_libraries(mtiny-simple PRIVATE
        mtiny-core
        mtiny-cpu
        ${Vulkan_LIBRARIES}
    )

    install(TARGETS mtiny-simple
            RUNTIME DESTINATION bin)

    # Reference (F32 CPU) inference driver — the correctness oracle.
    add_executable(mtiny-ref
        ref_inference.cpp
    )

    target_link_libraries(mtiny-ref PRIVATE
        mtiny-core
        llama
    )

    install(TARGETS mtiny-ref
            RUNTIME DESTINATION bin)

    # Ground-truth check against llama.cpp's own forward pass.
    add_executable(mtiny-gt
        gt_check.cpp
    )

    target_link_libraries(mtiny-gt PRIVATE
        llama
    )
endif()