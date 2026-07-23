#version 330 core

#include "common/pbr_lighting.glsl"
#include "common/tonemap.glsl"

uniform sampler2D baseMap;
uniform sampler2D mrMap;
uniform sampler2D normalMap;
uniform sampler2D aoMap;

in vec3 vPos;
in vec3 vN;
in vec2 vUV;
in vec4 vAlbedo;
in vec4 vT;
in vec3 vViewPos;
in vec4 vAmbientExposure;
in vec4 vDirDir;
in vec4 vDirColor;
in vec4 vPointPos;
in vec4 vPointColor;
in vec4 vMatRmur;
in vec4 vMatFlags;

out vec4 outColor;

vec3 perturb_normal(vec3 N, vec3 T, float signBit, vec3 mapN) {
    vec3 B = cross(N, T) * signBit;
    mat3 TBN = mat3(normalize(T), normalize(B), normalize(N));
    return normalize(TBN * mapN);
}

void main() {
    vec4 baseSample = texture(baseMap, vUV);
    vec4 base = baseSample * vAlbedo;

    float perceptualRoughness = vMatRmur.x;
    float metallic = vMatRmur.y;
    float unlit = vMatRmur.z;
    float reflectance = vMatRmur.w;

    // flags packed in vMatFlags.x: bit0=mr, bit1=normal, bit2=ao
    int flags = int(vMatFlags.x + 0.5);
    if ((flags & 1) != 0) {
        vec3 mr = texture(mrMap, vUV).rgb;
        perceptualRoughness = clamp(mr.g * vMatRmur.x, 0.089, 1.0);
        metallic = clamp(mr.b * vMatRmur.y, 0.0, 1.0);
    }

    float ao = 1.0;
    if ((flags & 4) != 0) {
        ao = texture(aoMap, vUV).r;
    }

    vec3 N = normalize(vN);
    if ((flags & 2) != 0) {
        vec3 mapN = texture(normalMap, vUV).xyz * 2.0 - 1.0;
        vec3 T = normalize(vT.xyz);
        T = normalize(T - N * dot(N, T));
        N = perturb_normal(N, T, vT.w, mapN);
    }

    if (unlit > 0.5) {
        outColor = vec4(tonemap_display(base.rgb), base.a);
        return;
    }

    vec3 V = normalize(vViewPos - vPos);
    vec3 ambient = vAmbientExposure.rgb;
    float exposure = vAmbientExposure.w;

    vec3 color = pbr_ambient(base.rgb, ambient, ao);

    if (vDirDir.w > 0.5) {
        vec3 L = normalize(vDirDir.xyz);
        color += pbr_light_direct(N, V, L, base.rgb, metallic, perceptualRoughness, reflectance, vDirColor.rgb);
    }

    if (vPointColor.w > 0.5) {
        vec3 toLight = vPointPos.xyz - vPos;
        float distSq = dot(toLight, toLight);
        float att = getDistanceAttenuation(distSq, vPointPos.w);
        vec3 L = toLight * inversesqrt(max(distSq, 1e-6));
        vec3 radiance = vPointColor.rgb * att;
        color += pbr_light_direct(N, V, L, base.rgb, metallic, perceptualRoughness, reflectance, radiance);
    }

    color = tonemap_display(color * exposure);
    outColor = vec4(color, base.a);
}
