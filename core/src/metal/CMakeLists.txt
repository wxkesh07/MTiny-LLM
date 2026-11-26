# Metal Backend (Apple Silicon / macOS / iOS)

if(APPLE)
    add_library(mtiny-metal STATIC
        metal_backend.mm
        metal_buffer.mm
        metal_shader.mm
        metal_pipeline.mm
        metal_graph.mm
        kernels/metal_kernels.metal
    )

    target_include_directories(mtiny-metal PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/core/include
    )

    target_link_libraries(mtiny-metal PRIVATE
        mtiny-core
        ${METAL_FRAMEWORK}
        ${METALKIT_FRAMEWORK}
        ${FOUNDATION_FRAMEWORK}
        ${QUARTZCORE_FRAMEWORK}
    )

    # Compile Metal shaders
    set_source_files_properties(kernels/metal_kernels.metal
        PROPERTIES
        COMPILE_FLAGS "-x metal -std=metal2.3 -fmodules -fcikernel"
        HEADER_FILE_ONLY FALSE
    )

    # Link as metallib
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/mtiny_kernels.metallib
        COMMAND xcrun -sdk macosx metallib
            -o ${CMAKE_CURRENT_BINARY_DIR}/mtiny_kernels.metallib
            ${CMAKE_CURRENT_BINARY_DIR}/kernels/metal_kernels.o
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/kernels/metal_kernels.o
        COMMENT "Creating Metal library"
    )

    add_custom_target(build_metal_lib DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/mtiny_kernels.metallib)
    add_dependencies(mtiny-metal build_metal_lib)

    # iOS specific
    if(IOS)
        set_target_properties(mtiny-metal PROPERTIES
            XCODE_ATTRIBUTE_SDKROOT iphoneos
            XCODE_ATTRIBUTE_ARCHS "arm64"
        )
    endif()

    install(TARGETS mtiny-metal
            LIBRARY DESTINATION lib
            ARCHIVE DESTINATION lib
            RUNTIME DESTINATION bin)
else()
    message(WARNING "Metal backend only available on Apple platforms")
endif()