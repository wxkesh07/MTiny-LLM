#version 460
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer Params {
    int B;
    int S;
    int H;
    float eps;
    int ldx;
    int ldy;
} params;

layout(set = 0, binding = 1, std430) readonly buffer Input { float x[]; };
layout(set = 0, binding = 2, std430) readonly buffer Weight { float w[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { float y[]; };

void main() {
    int idx = int(gl_GlobalInvocationID.x);
    int total = params.B * params.S;
    if (idx >= total) return;

    int b = idx / params.S;
    int s = idx % params.S;

    float sum_sq = 0.0f;
    for (int h = int(gl_LocalInvocationID.x); h < params.H; h += 256) {
        float val = x[b * params.ldx + s * params.H + h];
        sum_sq += val * val;
    }

    for (int offset = 128; offset > 0; offset >>= 1) {
        sum_sq += subgroupShuffle(sum_sq, offset);
    }
    sum_sq = subgroupBroadcastFirst(sum_sq);

    float rms = sqrt(sum_sq / params.H + params.eps);

    for (int h = int(gl_LocalInvocationID.x); h < params.H; h += 256) {
        float val = x[b * params.ldx + s * params.H + h];
        y[b * params.ldy + s * params.H + h] = (val / rms) * w[h];
    }
}