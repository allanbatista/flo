#version 450

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV;
layout(location = 3) in vec4 fragAlbedo;
layout(location = 4) in vec4 fragLight;
layout(location = 5) in vec3 fragViewPos;
layout(location = 6) in vec3 fragAmbient;
layout(location = 7) in vec3 fragMat;

layout(location = 0) out vec4 outColor;

// Dielectric F0 + Blinn-Phong-ish specular; roughness maps to shininess.
// Not full PBR, but gives the glossy "grape juice" look Bevy PBR has.
vec3 shade(vec3 albedo, vec3 N, vec3 L, vec3 V, float strength, vec3 ambient,
           float roughness, float metallic, float unlit) {
    if (unlit > 0.5) {
        return albedo;
    }
    N = normalize(N);
    L = normalize(L);
    V = normalize(V);
    float ndl = max(dot(N, L), 0.0) * strength;
    vec3 diffuse = albedo * (1.0 - metallic) * ndl;

    vec3 H = normalize(L + V);
    float rough = clamp(roughness, 0.04, 1.0);
    float shininess = mix(256.0, 4.0, rough * rough);
    float spec = pow(max(dot(N, H), 0.0), shininess) * strength;
    // Energy-ish: lower roughness => stronger highlight
    spec *= (1.0 - rough * 0.85);
    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    // Simple Fresnel
    float fre = pow(1.0 - max(dot(N, V), 0.0), 5.0);
    vec3 F = f0 + (1.0 - f0) * fre;
    vec3 specular = F * spec;

    return ambient * albedo + diffuse + specular;
}

void main() {
    vec3 color = shade(
        fragAlbedo.rgb,
        fragNormal,
        fragLight.xyz,
        fragViewPos - fragPos,
        fragLight.w,
        fragAmbient,
        fragMat.x,
        fragMat.y,
        fragMat.z
    );
    outColor = vec4(color, fragAlbedo.a);
}
