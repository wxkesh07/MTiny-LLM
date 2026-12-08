#version 460
#extension GL_KHR_shader_subgroup_basic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer Params {
    int B;
    int S;
    int H;
    int ldx;
    int ldqkv;
} params;

layout(set = 0, binding = 1, std430) readonly buffer Input { float x[]; };
layout(set = 0, binding = 2, std430) readonly buffer Weight { float w[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { float qkv[]; };

void main() {
    int idx = int(gl_GlobalInvocationID.x);
    int total = params.B * params.S * params.H * 3;
    if (idx >= total) return;

    int b = idx / (params.S * params.H * 3);
    int residual = idx % (params.S * params.H * 3);
    int s = residual / (params.H * 3);
    int h3 = residual % (params.H * 3);
    int head = h3 / params.H;
    int h = h3 % params.H;

    float sum = 0.0f;
    for (int k = 0; k < params.H; ++k) {
        float x_val = x[b * params.ldx + s * params.H + k];
        float w_val = w[k * (params.H * 3) + head * params.H + h];
        sum += x_val * w_val;
    }

    qkv[b * params.ldqkv + s * (params.H * 3) + head * params.H + h] = sum;
}