#version 450

#extension GL_GOOGLE_include_directive : enable

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inColor;
layout(location = 4) in vec4 inTangent;

// 256 bytes (desktop min maxPushConstantsSize is often 256)
layout(push_constant) uniform PushConstants {
    mat4 view_proj;
    mat4 model;
    vec4 view_pos_pad;          // xyz camera
    vec4 ambient_exposure;      // rgb ambient radiance, w = exposure
    vec4 dir_dir;               // xyz L (to light), w = 1 if active
    vec4 dir_color;             // rgb * illuminance
    vec4 point_pos_invr2;       // xyz position, w = 1/range^2
    vec4 point_color;           // rgb * intensity/(4π), w = 1 if active
    vec4 mat_rmur;              // roughness, metallic, unlit, reflectance
    // x = flags (bit0 mr, bit1 normal, bit2 ao), yzw = albedo.rgb
    vec4 mat_flags_albedo;
} pc;

layout(location = 0) out vec3 vPos;
layout(location = 1) out vec3 vN;
layout(location = 2) out vec2 vUV;
layout(location = 3) out vec4 vAlbedo;
layout(location = 4) out vec4 vT;
layout(location = 5) out vec3 vViewPos;
layout(location = 6) out vec4 vAmbientExposure;
layout(location = 7) out vec4 vDirDir;
layout(location = 8) out vec4 vDirColor;
layout(location = 9) out vec4 vPointPos;
layout(location = 10) out vec4 vPointColor;
layout(location = 11) out vec4 vMatRmur;
layout(location = 12) out vec4 vMatFlags;

void main() {
    vec4 world = pc.model * vec4(inPosition, 1.0);
    vPos = world.xyz;
    mat3 nmat = mat3(pc.model);
    vN = normalize(nmat * inNormal);
    vUV = inUV;
    vAlbedo = vec4(pc.mat_flags_albedo.yzw, 1.0) * inColor;
    vec3 tw = normalize(nmat * inTangent.xyz);
    vT = vec4(tw, inTangent.w);
    vViewPos = pc.view_pos_pad.xyz;
    vAmbientExposure = pc.ambient_exposure;
    vDirDir = pc.dir_dir;
    vDirColor = pc.dir_color;
    vPointPos = pc.point_pos_invr2;
    vPointColor = pc.point_color;
    vMatRmur = pc.mat_rmur;
    // flags only in .x (yzw were albedo)
    vMatFlags = vec4(pc.mat_flags_albedo.x, 0.0, 0.0, 0.0);
    gl_Position = pc.view_proj * world;
}
