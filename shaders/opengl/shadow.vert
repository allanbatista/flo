#version 330 core

// Depth-only shadow vertex shader (OpenGL). Light matrix via uniform so one
// program renders many views (CSM cascades, spot maps, point faces).

layout(location = 0) in vec3 inPosition;
layout(location = 5) in vec4 inModel0;
layout(location = 6) in vec4 inModel1;
layout(location = 7) in vec4 inModel2;
layout(location = 8) in vec4 inModel3;

uniform mat4 u_light_view_proj;

out vec3 vWorld;

void main() {
    mat4 model = mat4(inModel0, inModel1, inModel2, inModel3);
    vec4 world = model * vec4(inPosition, 1.0);
    vWorld = world.xyz;
    gl_Position = u_light_view_proj * world;
}
