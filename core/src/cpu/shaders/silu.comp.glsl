#version 460
#extension GL_KHR_shader_subgroup_basic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer Params {
    int N;
} params;

layout(set = 0, binding = 1, std430) readonly buffer Input { float x[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Output { float y[]; };

void main() {
    int idx = int(gl_GlobalInvocationID.x);
    if (idx >= params.N) return;

    float val = x[idx];
    float sig = 1.0 / (1.0 + exp(-val));
    y[idx] = val * sig;
}