#version 450

#extension GL_GOOGLE_include_directive : enable
#define FRAME_UBO_LAYOUT layout(set = 0, binding = 0, std140)
#include "common/scene_frame.glsl"

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inColor;
layout(location = 4) in vec4 inTangent;
// Per-instance model matrix (columns), input rate INSTANCE.
layout(location = 5) in vec4 inModel0;
layout(location = 6) in vec4 inModel1;
layout(location = 7) in vec4 inModel2;
layout(location = 8) in vec4 inModel3;

layout(location = 0) out vec3 vPos;
layout(location = 1) out vec3 vN;
layout(location = 2) out vec2 vUV;
layout(location = 3) out vec4 vColor;
layout(location = 4) out vec4 vT;

void main() {
    mat4 model = mat4(inModel0, inModel1, inModel2, inModel3);
    vec4 world = model * vec4(inPosition, 1.0);
    vPos = world.xyz;
    mat3 nmat = mat3(model);
    vN = normalize(nmat * inNormal);
    vUV = inUV;
    vColor = inColor;
    vec3 tw = normalize(nmat * inTangent.xyz);
    vT = vec4(tw, inTangent.w);
    gl_Position = frame.view_proj * world;
}
