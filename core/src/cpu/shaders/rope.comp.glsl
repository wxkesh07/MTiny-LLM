#version 460
#extension GL_KHR_shader_subgroup_basic : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer Params {
    int B;
    int S;
    int H;
    int pos;
    float theta;
    int ldx;
    int ldy;
} params;

layout(set = 0, binding = 1, std430) readonly buffer Input { float x[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Output { float y[]; };

void main() {
    int idx = int(gl_GlobalInvocationID.x);
    int total = params.B * params.S * params.H;
    if (idx >= total) return;

    int b = idx / (params.S * params.H);
    int residual = idx % (params.S * params.H);
    int s = residual / params.H;
    int h = residual % params.H;

    int pos = params.pos + s;
    int half_h = params.H / 2;
    int pair = h % half_h;

    float freq = exp(-log(params.theta) * (2.0 * pair) / half_h);
    float angle = pos * freq;
    float sin_a = sin(angle);
    float cos_a = cos(angle);

    float x1 = x[b * params.ldx + s * params.H + h];
    float x2 = x[b * params.ldx + s * params.H + (h ^ 1)];

    if (h < half_h) {
        y[b * params.ldy + s * params.H + h] = x1 * cos_a - x2 * sin_a;
    } else {
        y[b * params.ldy + s * params.H + h] = x1 * cos_a + x2 * sin_a;
    }
}