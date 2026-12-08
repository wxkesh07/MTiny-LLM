#version 460
#extension GL_KHR_shader_subgroup_basic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer Params {
    int N;
    int op;
} params;

layout(set = 0, binding = 1, std430) readonly buffer InputA { float a[]; };
layout(set = 0, binding = 2, std430) readonly buffer InputB { float b[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { float o[]; };

void main() {
    int idx = int(gl_GlobalInvocationID.x);
    if (idx >= params.N) return;

    switch (params.op) {
        case 0: o[idx] = a[idx] + b[idx]; break;  // Add
        case 1: o[idx] = a[idx] * b[idx]; break;  // Mul
        case 2: o[idx] = a[idx]; break;           // Copy
    }
}