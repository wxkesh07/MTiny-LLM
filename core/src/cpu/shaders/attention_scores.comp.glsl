#version 460
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer Params {
    int B;
    int S;
    int H;
    float scale;
    int ldq;
    int ldk;
    int lds;
} params;

layout(set = 0, binding = 1, std430) readonly buffer InputQ { float q[]; };
layout(set = 0, binding = 2, std430) readonly buffer InputK { float k[]; };
layout(set = 0, binding = 3, std430) writeonly buffer OutputS { float s[]; };

void main() {
    int b = int(gl_WorkGroupID.z);
    int i = int(gl_WorkGroupID.y) * 16 + int(gl_LocalInvocationID.y);
    int j = int(gl_WorkGroupID.x) * 16 + int(gl_LocalInvocationID.x);

    if (b >= params.B || i >= params.S || j >= params.S) return;

    if (j > i) {
        s[b * params.lds + i * params.S + j] = -1e9f;
        return;
    }

    float sum = 0.0f;
    for (int h = 0; h < params.H; ++h) {
        float q_val = q[b * params.ldq + i * params.H + h];
        float k_val = k[b * params.ldk + j * params.H + h];
        sum += q_val * k_val;
    }

    s[b * params.lds + i * params.S + j] = sum * params.scale;
}