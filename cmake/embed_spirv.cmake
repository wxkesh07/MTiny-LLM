# Embed SPIR-V binary as C++ header
# Usage: cmake -P embed_spirv.cmake (with SHADER_FILE, HEADER_FILE, IMPL_FILE, VAR_NAME env vars)

cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED ENV{SHADER_FILE} OR NOT DEFINED ENV{HEADER_FILE} OR NOT DEFINED ENV{IMPL_FILE} OR NOT DEFINED ENV{VAR_NAME})
    message(FATAL_ERROR "Missing required environment variables: SHADER_FILE, HEADER_FILE, IMPL_FILE, VAR_NAME")
endif()

set(shader $ENV{SHADER_FILE})
set(output $ENV{HEADER_FILE})
set(impl_output $ENV{IMPL_FILE})
set(varname $ENV{VAR_NAME})

# Read SPIR-V binary
file(READ ${shader} SPIRV_HEX HEX)
string(LENGTH "${SPIRV_HEX}" HEX_LEN)
math(EXPR BYTE_LEN "${HEX_LEN} / 2")
math(EXPR WORD_COUNT "${BYTE_LEN} / 4")

# Generate C++ header
file(WRITE ${output}
"// Auto-generated from ${shader} - DO NOT EDIT\n"
"#pragma once\n"
"#include <cstdint>\n"
"#include <array>\n\n"
"namespace mtiny {\n"
"namespace shaders {\n\n"
"extern const std::array<uint32_t, ${WORD_COUNT}> ${varname};\n\n"
"} // namespace shaders\n"
"} // namespace mtiny\n"
)

# Generate implementation file with actual data
# The header file is named ${shader_name}.spv.h, so we need to include that exact name
# Extract shader name from varname (which is ${shader_name}_spv)
string(REGEX MATCH "^(.+)_spv$" _ ${varname})
set(shader_name ${CMAKE_MATCH_1})
file(WRITE ${impl_output}
"// Auto-generated from ${shader} - DO NOT EDIT\n"
"#include \"${shader_name}.spv.h\"\n\n"
"namespace mtiny {\n"
"namespace shaders {\n\n"
"const std::array<uint32_t, ${WORD_COUNT}> ${varname} = {\n"
)

# Convert binary to uint32_t values
set(INDEX 0)
while(INDEX LESS ${BYTE_LEN})
    math(EXPR POS "${INDEX} * 2")
    string(SUBSTRING "${SPIRV_HEX}" ${POS} 8 HEX_WORD)
    # Little-endian: bytes are in reverse order in hex string
    string(SUBSTRING "${HEX_WORD}" 6 2 B0)
    string(SUBSTRING "${HEX_WORD}" 4 2 B1)
    string(SUBSTRING "${HEX_WORD}" 2 2 B2)
    string(SUBSTRING "${HEX_WORD}" 0 2 B3)
    string(CONCAT UINT32_HEX "0x" ${B0} ${B1} ${B2} ${B3})

    file(APPEND ${impl_output} "    ${UINT32_HEX},\n")

    math(EXPR INDEX "${INDEX} + 4")
endwhile()

file(APPEND ${impl_output}
"};\n\n"
"} // namespace shaders\n"
"} // namespace mtiny\n"
)