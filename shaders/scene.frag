#version 450

#extension GL_GOOGLE_include_directive : enable
#define FRAME_UBO_LAYOUT layout(set = 0, binding = 0, std140)
#include "common/scene_frame.glsl"
#include "common/pbr_lighting.glsl"

// Tonemapping LUT (sampled by tonemap.glsl); declared before the include.
layout(set = 0, binding = 3) uniform sampler3D dt_lut;
#include "common/tonemap.glsl"

layout(set = 0, binding = 1) uniform sampler2DShadow shadowMap;
layout(set = 0, binding = 2) uniform sampler2DShadow spotShadowMap;
layout(set = 0, binding = 4) uniform sampler2DShadow pointShadowMap;

layout(set = 1, binding = 0) uniform sampler2D baseMap;
layout(set = 1, binding = 1) uniform sampler2D mrMap;
layout(set = 1, binding = 2) uniform sampler2D normalMap;
layout(set = 1, binding = 3) uniform sampler2D aoMap;
layout(set = 1, binding = 4) uniform sampler2D emissiveMap;

// tex flags bits: 1 = mr, 2 = normal, 4 = ao, 8 = emissive
// alpha mode: 0 opaque, 1 mask (cutoff in emissive.w), 2 blend,
//             3 premultiplied, 4 additive, 5 multiply
layout(push_constant) uniform Material {
    vec4 albedo;     // rgba factor
    vec4 emissive;   // rgb emissive, w = alpha cutoff
    vec4 rmur;       // roughness, metallic, unlit, reflectance
    vec4 flags_mode; // x = tex flags, y = alpha mode, z = double_sided, w = recv shadows
    vec4 uv_xform;   // Affine2 matrix2 (x_axis.xy, y_axis.xy)
    vec4 uv_extra;   // xy = UV translation, z = emissive exposure weight
} mat;

// Apply the StandardMaterial UV transform (Affine2).
vec2 xform_uv(vec2 uv) {
    return mat.uv_xform.xy * uv.x + mat.uv_xform.zw * uv.y + mat.uv_extra.xy;
}

layout(location = 0) in vec3 vPos;
layout(location = 1) in vec3 vN;
layout(location = 2) in vec2 vUV;
layout(location = 3) in vec4 vColor;
layout(location = 4) in vec4 vT;

layout(location = 0) out vec4 outColor;

vec3 perturb_normal(vec3 N, vec3 T, float signBit, vec3 mapN) {
    vec3 B = cross(N, T) * signBit;
    mat3 TBN = mat3(normalize(T), normalize(B), normalize(N));
    return normalize(TBN * mapN);
}

// PCF 3x3 shadow lookup into cascade column `col` of an `n`-wide atlas.
// 1.0 = fully lit. Vulkan: framebuffer row 0 is ndc.y = -1 (y-flipped pass).
float shadow_pcf(sampler2DShadow map, mat4 light_space, vec4 params,
                 vec3 worldPos, vec3 N, float col, float n) {
    if (params.x < 0.5) {
        return 1.0;
    }
    vec3 sampleWorld = worldPos + N * params.w;
    vec4 clip = light_space * vec4(sampleWorld, 1.0);
    vec3 ndc = clip.xyz / clip.w;
    if (clip.w <= 0.0 || abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    // Remap [-1,1] to this cascade's atlas column.
    vec2 uv = vec2((0.5 + 0.5 * ndc.x + col) / n, 0.5 - 0.5 * ndc.y);
    float ref = ndc.z - params.z;
    vec2 texel = vec2(params.y / n, params.y);
    float sum = 0.0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            sum += texture(map, vec3(uv + vec2(dx, dy) * texel, ref));
        }
    }
    return sum / 9.0;
}

// Directional CSM: pick a cascade by view distance, then PCF that column.
float shadow_directional(vec3 worldPos, vec3 N) {
    float vdist = distance(worldPos, frame.view_pos.xyz);
    float col = (vdist < frame.csm.x) ? 0.0 : 1.0;
    mat4 ls = (col < 0.5) ? frame.light_space : frame.light_space_far;
    return shadow_pcf(shadowMap, ls, frame.shadow_params, worldPos, N, col, frame.csm.y);
}

// Point-light cube shadow: pick a cube face from the light→fragment direction,
// then PCF that column of the 6-wide depth atlas.
float shadow_point(vec3 worldPos, vec3 N) {
    if (frame.point_shadow_params.x < 0.5) {
        return 1.0;
    }
    vec3 d = worldPos - frame.point_shadow_pos.xyz;
    vec3 ad = abs(d);
    float face;
    if (ad.x >= ad.y && ad.x >= ad.z) face = d.x > 0.0 ? 0.0 : 1.0;
    else if (ad.y >= ad.z)            face = d.y > 0.0 ? 2.0 : 3.0;
    else                              face = d.z > 0.0 ? 4.0 : 5.0;
    mat4 ls = frame.point_light_space[int(face)];
    return shadow_pcf(pointShadowMap, ls, frame.point_shadow_params, worldPos, N, face, 6.0);
}

void main() {
    vec2 uv = xform_uv(vUV);
    vec4 base = texture(baseMap, uv) * mat.albedo * vColor;

    int flags = int(mat.flags_mode.x + 0.5);
    int alphaMode = int(mat.flags_mode.y + 0.5);
    if (alphaMode == 1 && base.a < mat.emissive.w) {
        discard;
    }
    // Bevy: Opaque/Mask write alpha 1; transparent modes keep base alpha.
    float outA = (alphaMode >= 2) ? base.a : 1.0;

    float perceptualRoughness = mat.rmur.x;
    float metallic = mat.rmur.y;
    float unlit = mat.rmur.z;
    float reflectance = mat.rmur.w;

    if ((flags & 1) != 0) {
        vec3 mr = texture(mrMap, uv).rgb;
        perceptualRoughness = clamp(mr.g * mat.rmur.x, 0.089, 1.0);
        metallic = clamp(mr.b * mat.rmur.y, 0.0, 1.0);
    }

    float ao = 1.0;
    if ((flags & 4) != 0) {
        ao = texture(aoMap, uv).r;
    }

    vec3 N = normalize(vN);
    // Bevy double-sided: flip the normal on back faces.
    if (mat.flags_mode.z > 0.5 && !gl_FrontFacing) {
        N = -N;
    }
    if ((flags & 2) != 0) {
        vec3 mapN = texture(normalMap, uv).xyz * 2.0 - 1.0;
        vec3 T = normalize(vT.xyz);
        T = normalize(T - N * dot(N, T));
        N = perturb_normal(N, T, vT.w, mapN);
    }

    vec3 emissive = mat.emissive.rgb;
    if ((flags & 8) != 0) {
        emissive *= texture(emissiveMap, uv).rgb;
    }

    if (unlit > 0.5) {
        vec3 uc = tonemap_display(base.rgb, int(frame.tonemap.x + 0.5), frame.tonemap.y);
        // Bevy additive: rgb premultiplied by alpha, alpha 0 (dst keeps full weight).
        if (alphaMode == 4) {
            uc *= outA;
            outA = 0.0;
        }
        outColor = vec4(uc, outA);
        return;
    }

    vec3 V = normalize(frame.view_pos.xyz - vPos);
    vec3 color = pbr_ambient(base.rgb, frame.ambient_exposure.rgb, ao);

    int n = int(frame.view_pos.w + 0.5);
    // Extraction orders directional lights first.
    vec3 fogDirToLight =
        (n > 0 && int(frame.lights[0].dir_type.w + 0.5) == 0)
            ? normalize(frame.lights[0].dir_type.xyz)
            : vec3(0.0);
    for (int i = 0; i < n; ++i) {
        Light light = frame.lights[i];
        int t = int(light.dir_type.w + 0.5);
        vec3 L;
        vec3 radiance;
        if (t == 0) {
            L = normalize(light.dir_type.xyz);
            radiance = light.color_shadow.rgb;
            // mat.flags_mode.w = receives shadows
            if (light.color_shadow.w > 0.5 && mat.flags_mode.w > 0.5) {
                radiance *= shadow_directional(vPos, N);
            }
        } else {
            vec3 toLight = light.pos_range.xyz - vPos;
            float distSq = dot(toLight, toLight);
            float att = getDistanceAttenuation(distSq, light.pos_range.w);
            L = toLight * inversesqrt(max(distSq, 1e-6));
            if (t == 2) {
                // Filament/Bevy spot cone falloff
                float cd = dot(-L, light.dir_type.xyz);
                float satt = clamp((cd - light.cone.x) * light.cone.y, 0.0, 1.0);
                att *= satt * satt;
                if (light.color_shadow.w > 0.5 && mat.flags_mode.w > 0.5) {
                    att *= shadow_pcf(spotShadowMap, frame.spot_light_space,
                                      frame.spot_shadow_params, vPos, N, 0.0, 1.0);
                }
            } else if (t == 1 && light.color_shadow.w > 0.5 && mat.flags_mode.w > 0.5) {
                att *= shadow_point(vPos, N);
            }
            radiance = light.color_shadow.rgb * att;
        }
        color += pbr_light_direct(
            N, V, L, base.rgb, metallic, perceptualRoughness, reflectance, radiance);
    }

    // Bevy: exposure on the lit surface, then emissive added — emissive is
    // display-referred by default (emissive_exposure_weight = 0), only scaled
    // by exposure as the weight rises. Fog after, before tonemapping.
    float exposure = frame.ambient_exposure.w;
    color *= exposure;
    color += emissive * outA * mix(1.0, exposure, mat.uv_extra.z);
    color = apply_distance_fog(color, vPos, -V, fogDirToLight);
    color = tonemap_display(color, int(frame.tonemap.x + 0.5), frame.tonemap.y);
    // Bevy additive: rgb premultiplied by alpha, alpha 0 (dst keeps full weight).
    if (alphaMode == 4) {
        color *= outA;
        outA = 0.0;
    }
    outColor = vec4(color, outA);
}
