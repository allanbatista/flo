#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inColor;

layout(push_constant) uniform PushConstants {
    mat4 view_proj;
    vec4 light_dir_strength;
    vec4 view_pos;
    vec4 ambient;
    vec4 mat_params; // roughness, metallic, unlit, has_mr_map (1 if binding1 is real)
} pc;

layout(location = 0) out vec3 fragPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragUV;
layout(location = 3) out vec4 fragAlbedo;
layout(location = 4) out vec4 fragLight;
layout(location = 5) out vec3 fragViewPos;
layout(location = 6) out vec3 fragAmbient;
layout(location = 7) out vec4 fragMat; // roughness, metallic, unlit, has_mr

void main() {
    fragPos = inPosition;
    fragNormal = inNormal;
    fragUV = inUV;
    fragAlbedo = inColor;
    fragLight = pc.light_dir_strength;
    fragViewPos = pc.view_pos.xyz;
    fragAmbient = pc.ambient.rgb;
    fragMat = pc.mat_params;
    gl_Position = pc.view_proj * vec4(inPosition, 1.0);
}
