#version 450

// World-space vertices (model + lighting applied on CPU). Color is final shaded RGB.
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inColor;

layout(push_constant) uniform PushConstants {
    mat4 view_proj;
} pc;

layout(location = 0) out vec4 fragColor;

void main() {
    fragColor = inColor;
    gl_Position = pc.view_proj * vec4(inPosition, 1.0);
}
