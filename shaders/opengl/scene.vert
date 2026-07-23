#version 330 core

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inColor;
layout(location = 4) in vec4 inTangent;

uniform mat4 u_view_proj;
uniform vec3 u_view_pos;
uniform vec4 u_ambient_exposure;
uniform vec4 u_dir_dir;
uniform vec4 u_dir_color;
uniform vec4 u_point_pos;
uniform vec4 u_point_color;
uniform vec4 u_mat_rmur;
uniform vec4 u_mat_flags;

out vec3 vPos;
out vec3 vN;
out vec2 vUV;
out vec4 vAlbedo;
out vec4 vT;
out vec3 vViewPos;
out vec4 vAmbientExposure;
out vec4 vDirDir;
out vec4 vDirColor;
out vec4 vPointPos;
out vec4 vPointColor;
out vec4 vMatRmur;
out vec4 vMatFlags;

void main() {
    vPos = inPosition;
    vN = inNormal;
    vUV = inUV;
    vAlbedo = inColor;
    vT = inTangent;
    vViewPos = u_view_pos;
    vAmbientExposure = u_ambient_exposure;
    vDirDir = u_dir_dir;
    vDirColor = u_dir_color;
    vPointPos = u_point_pos;
    vPointColor = u_point_color;
    vMatRmur = u_mat_rmur;
    vMatFlags = u_mat_flags;
    gl_Position = u_view_proj * vec4(inPosition, 1.0);
}
