#version 460
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer Params {
    int B;
    int S;
    int lds;
} params;

layout(set = 0, binding = 1, std430) buffer Scores { float s[]; };

void main() {
    int idx = int(gl_GlobalInvocationID.x);
    int total = params.B * params.S;
    if (idx >= total) return;

    int b = idx / params.S;
    int i = idx % params.S;

    float max_val = -1e9f;
    for (int j = int(gl_LocalInvocationID.x); j <= i; j += 256) {
        float val = s[b * params.lds + i * params.S + j];
        if (val > max_val) max_val = val;
    }

    for (int offset = 128; offset > 0; offset >>= 1) {
        float other = subgroupShuffle(max_val, offset);
        if (other > max_val) max_val = other;
    }
    max_val = subgroupBroadcastFirst(max_val);

    float sum = 0.0f;
    for (int j = int(gl_LocalInvocationID.x); j <= i; j += 256) {
        int idx2 = b * params.lds + i * params.S + j;
        float val = exp(s[idx2] - max_val);
        s[idx2] = val;
        sum += val;
    }

    for (int offset = 128; offset > 0; offset >>= 1) {
        sum += subgroupShuffle(sum, offset);
    }
    sum = subgroupBroadcastFirst(sum);

    for (int j = int(gl_LocalInvocationID.x); j <= i; j += 256) {
        int idx2 = b * params.lds + i * params.S + j;
        s[idx2] /= sum;
    }
}