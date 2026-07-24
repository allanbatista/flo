#version 450

// Dedicated depth-only vertex shader. The light view-projection comes from a
// push constant (not the frame UBO) so one pipeline can render many views:
// directional CSM cascades, spot maps, point-light cube faces.

layout(location = 0) in vec3 inPosition;
// locations 1-4 (normal/uv/color/tangent) are ignored here.
layout(location = 5) in vec4 inModel0;
layout(location = 6) in vec4 inModel1;
layout(location = 7) in vec4 inModel2;
layout(location = 8) in vec4 inModel3;

layout(push_constant) uniform ShadowPush {
    mat4 light_view_proj;
    // xyz = light position (point shadows), w = 1/range
    vec4 light_pos_invrange;
} pc;

// For point shadows: world position → distance stored by shadow_point.frag.
layout(location = 0) out vec3 vWorld;

void main() {
    mat4 model = mat4(inModel0, inModel1, inModel2, inModel3);
    vec4 world = model * vec4(inPosition, 1.0);
    vWorld = world.xyz;
    gl_Position = pc.light_view_proj * world;
}
