#version 330 core

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inColor;

uniform mat4 u_view_proj;

out vec4 fragColor;

void main() {
    fragColor = inColor;
    gl_Position = u_view_proj * vec4(inPosition, 1.0);
}
