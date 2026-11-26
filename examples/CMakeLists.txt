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
endif()