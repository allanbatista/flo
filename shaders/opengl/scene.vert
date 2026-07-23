#version 330 core

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inColor;

uniform mat4 u_view_proj;
uniform vec4 u_light_dir_strength;
uniform vec3 u_view_pos;
uniform vec3 u_ambient;
uniform vec4 u_mat_params; // roughness, metallic, unlit, has_mr

out vec3 fragPos;
out vec3 fragNormal;
out vec2 fragUV;
out vec4 fragAlbedo;
out vec4 fragLight;
out vec3 fragViewPos;
out vec3 fragAmbient;
out vec4 fragMat;

void main() {
    fragPos = inPosition;
    fragNormal = inNormal;
    fragUV = inUV;
    fragAlbedo = inColor;
    fragLight = u_light_dir_strength;
    fragViewPos = u_view_pos;
    fragAmbient = u_ambient;
    fragMat = u_mat_params;
    gl_Position = u_view_proj * vec4(inPosition, 1.0);
}
