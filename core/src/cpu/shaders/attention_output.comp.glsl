#version 460
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer Params {
    int B;
    int S;
    int H;
    int lda;
    int ldv;
    int ldo;
} params;

layout(set = 0, binding = 1, std430) readonly buffer InputAttn { float a[]; };
layout(set = 0, binding = 2, std430) readonly buffer InputV { float v[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { float o[]; };

void main() {
    int b = int(gl_WorkGroupID.z);
    int i = int(gl_WorkGroupID.y) * 16 + int(gl_LocalInvocationID.y);
    int h = int(gl_WorkGroupID.x) * 16 + int(gl_LocalInvocationID.x);

    if (b >= params.B || i >= params.S || h >= params.H) return;

    float sum = 0.0f;
    for (int j = 0; j <= i; ++j) {
        float a_val = a[b * params.lda + i * params.S + j];
        float v_val = v[b * params.ldv + j * params.H + h];
        sum += a_val * v_val;
    }

    o[b * params.ldo + i * params.H + h] = sum;
}