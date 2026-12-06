// Shared declarations: buffer-device-address pointer types and helpers.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_integer_dot_product : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer PF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer PI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer PU32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer PU32x2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer PU32x4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer PF32x4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer PF32x2 { vec2 v[]; };

// int8 activation blob (per token, K elements): qs int8[K] at +0, then meta vec2[K/16] at +K:
//   meta[g] = (scale d of the 32-block holding group g, d * sum of the 16 quants of group g)
int sdot4(uint a, uint b) { return dotPacked4x8EXT(int(a), int(b)); }
// bytes in [0,127] minus c per byte (c <= 127): result reinterpreted as signed int8 lanes
uint sub_bytes(uint v, uint c4) { return ((v | 0x80808080u) - c4) ^ 0x80808080u; }
layout(buffer_reference, std430, buffer_reference_align = 2) buffer PF16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer PU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer PU16x2 { u16vec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) buffer PU8 { uint8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer PU64 { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer PCU32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer PCF32 { float v[]; };

float sigmoidf(float x) { return 1.0 / (1.0 + exp(-x)); }

// MoE gated unit: SwiGLU silu(g) * u with ACT_SILU (qwen4exp), else inkling's SiTU (push constants beta, lb)
#ifdef ACT_SILU
#define GLU(g, u) ((g) / (1.0 + exp(-(g))) * (u))
#else
#define GLU(g, u) (pc.beta * tanh_safe((g) / pc.beta) * sigmoidf(g) * (pc.lb * tanh_safe((u) / pc.lb)))
#endif

// tanh that stays finite for large |x| (GLSL tanh may produce NaN via exp overflow on some drivers)
float tanh_safe(float x) {
    float e = exp(-2.0 * abs(x));
    float t = (1.0 - e) / (1.0 + e);
    return x < 0.0 ? -t : t;
}

// byte i (0..3) of u as unsigned
uint byte_of(uint u, uint i) { return (u >> (8u * i)) & 0xFFu; }
int sbyte_of(uint u, uint i) { return int(u << (24u - 8u * i)) >> 24; }
