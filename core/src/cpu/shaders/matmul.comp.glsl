#version 460
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer Params {
    int B;
    int M;
    int K;
    int N;
    int lda;
    int ldb;
    int ldc;
    bool trans_a;
    bool trans_b;
} params;

layout(set = 0, binding = 1, std430) readonly buffer InputA { float a[]; };
layout(set = 0, binding = 2, std430) readonly buffer InputB { float b[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { float c[]; };

shared float As[16][16];
shared float Bs[16][16];

void main() {
    int batch = int(gl_WorkGroupID.z);
    int row = int(gl_WorkGroupID.y) * 16 + int(int(gl_LocalInvocationID.y));
    int col = int(gl_WorkGroupID.x) * 16 + int(int(gl_LocalInvocationID.x));

    if (batch >= params.B || row >= params.M || col >= params.N) return;

    float sum = 0.0f;

    for (int tile = 0; tile < (params.K + 15) / 16; ++tile) {
        int tiled_k = tile * 16;

        int a_row = params.trans_a ? tiled_k + int(gl_LocalInvocationID.x) : row;
        int a_col = params.trans_a ? row : tiled_k + int(gl_LocalInvocationID.x);
        if (batch < params.B && a_row < params.M && a_col < params.K) {
            As[int(gl_LocalInvocationID.y)][int(gl_LocalInvocationID.x)] =
                a[batch * params.lda + a_row * (params.trans_a ? 1 : params.K) + a_col];
        } else {
            As[int(gl_LocalInvocationID.y)][int(gl_LocalInvocationID.x)] = 0.0f;
        }

        int b_row = params.trans_b ? tiled_k + int(gl_LocalInvocationID.y) : col;
        int b_col = params.trans_b ? col : tiled_k + int(gl_LocalInvocationID.y);
        if (batch < params.B && b_row < params.K && b_col < params.N) {
            Bs[int(gl_LocalInvocationID.y)][int(gl_LocalInvocationID.x)] =
                b[batch * params.ldb + b_row * (params.trans_b ? 1 : params.N) + b_col];
        } else {
            Bs[int(gl_LocalInvocationID.y)][int(gl_LocalInvocationID.x)] = 0.0f;
        }

        barrier();

        for (int k = 0; k < 16; ++k) {
            sum += As[int(gl_LocalInvocationID.y)][k] * Bs[k][int(gl_LocalInvocationID.x)];
        }

        barrier();
    }

    c[batch * params.ldc + row * params.N + col] = sum;
}