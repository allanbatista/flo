// Bevy 0.19 / Filament-compatible microfacet BRDF (subset used by StandardMaterial forward).
// Ported from bevy_pbr pbr_lighting.wgsl: D_GGX, V_SmithGGXCorrelated, F_Schlick, specular.

#ifndef PBR_LIGHTING_GLSL
#define PBR_LIGHTING_GLSL

const float PBR_PI = 3.14159265358979323846;

float saturate_f(float x) { return clamp(x, 0.0, 1.0); }

// perceptualRoughness → α (Bevy clamps to 0.089)
float perceptualRoughnessToRoughness(float perceptualRoughness) {
    float r = clamp(perceptualRoughness, 0.089, 1.0);
    return r * r;
}

// D_GGX — Bevy pbr_lighting.wgsl
float D_GGX(float roughness, float NdotH) {
    float oneMinusNdotHSquared = 1.0 - NdotH * NdotH;
    float a = NdotH * roughness;
    float k = roughness / (oneMinusNdotHSquared + a * a);
    float d = k * k * (1.0 / PBR_PI);
    return d;
}

// V_SmithGGXCorrelated — Bevy
float V_SmithGGXCorrelated(float roughness, float NdotV, float NdotL) {
    float a2 = roughness * roughness;
    float lambdaV = NdotL * sqrt((NdotV - a2 * NdotV) * NdotV + a2);
    float lambdaL = NdotV * sqrt((NdotL - a2 * NdotL) * NdotL + a2);
    return 0.5 / max(lambdaV + lambdaL, 1e-5);
}

// F_Schlick vec3 — Bevy
vec3 F_Schlick(vec3 f0, float f90, float VdotH) {
    return f0 + (f90 - f0) * pow(1.0 - VdotH, 5.0);
}

vec3 fresnel(vec3 f0, float LdotH) {
    float f90 = saturate_f(dot(f0, vec3(50.0 * 0.33)));
    return F_Schlick(f0, f90, LdotH);
}

// Lambert diffuse (mobile-friendly; Bevy uses Burley — residual accepted)
vec3 Fd_Lambert(vec3 diffuseColor) {
    return diffuseColor * (1.0 / PBR_PI);
}

// F0 from reflectance (Bevy glTF: reflectance default 0.5 → 0.16 * r^2 = 0.04)
vec3 f0_from_reflectance(float reflectance) {
    float r = reflectance * reflectance * 0.16;
    return vec3(r);
}

// Direct light contribution (directional or pre-attenuated point color*intensity)
// L = direction from surface toward light (normalized)
// lightRadiance = premultiplied light color (includes illuminance or I/(4π)*att)
vec3 pbr_light_direct(
    vec3 N, vec3 V, vec3 L,
    vec3 albedo, float metallic, float perceptualRoughness, float reflectance,
    vec3 lightRadiance
) {
    float NdotL = saturate_f(dot(N, L));
    if (NdotL <= 0.0) {
        return vec3(0.0);
    }
    float roughness = perceptualRoughnessToRoughness(perceptualRoughness);
    vec3 H = normalize(L + V);
    float NdotV = max(dot(N, V), 1e-4);
    float NdotH = saturate_f(dot(N, H));
    float LdotH = saturate_f(dot(L, H));

    vec3 diffuseColor = albedo * (1.0 - metallic);
    vec3 F0 = mix(f0_from_reflectance(reflectance), albedo, metallic);

    float D = D_GGX(roughness, NdotH);
    float Vis = V_SmithGGXCorrelated(roughness, NdotV, NdotL);
    vec3 F = fresnel(F0, LdotH);
    vec3 Fr = (D * Vis) * F;
    // Multiscatter energy compensation (Filament/Bevy simplified without F_ab LUT)
    Fr *= 1.0 + F0 * (1.0 / max(0.1, F0.x + F0.y + F0.z) - 1.0) * 0.1;

    vec3 Fd = Fd_Lambert(diffuseColor);
    // Bevy: color = (diffuse + specular) * NdotL * light.color
    return (Fd + Fr) * NdotL * lightRadiance;
}

// Ambient: Bevy ambient_color * brightness (cd/m²), then * exposure later
vec3 pbr_ambient(vec3 albedo, vec3 ambientRadiance, float ao) {
    return albedo * ambientRadiance * ao;
}

// Distance attenuation (Bevy/Filament smooth range)
float getDistanceAttenuation(float distanceSquare, float inverseRangeSquared) {
    float factor = distanceSquare * inverseRangeSquared;
    float smoothFactor = saturate_f(1.0 - factor * factor);
    return (smoothFactor * smoothFactor) / max(distanceSquare, 1e-4);
}

#endif
