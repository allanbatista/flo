#version 330 core

in vec3 fragPos;
in vec3 fragNormal;
in vec2 fragUV;
in vec4 fragAlbedo;
in vec4 fragLight;
in vec3 fragViewPos;
in vec3 fragAmbient;
in vec4 fragMat;

uniform sampler2D u_base;
uniform sampler2D u_mr;

out vec4 outColor;

vec3 shade(vec3 albedo, vec3 N, vec3 L, vec3 V, float strength, vec3 ambient,
           float roughness, float metallic, float unlit) {
    if (unlit > 0.5) return albedo;
    N = normalize(N);
    L = normalize(L);
    V = normalize(V);
    float ndl = max(dot(N, L), 0.0) * strength;
    vec3 diffuse = albedo * (1.0 - metallic) * ndl;
    vec3 H = normalize(L + V);
    float rough = clamp(roughness, 0.04, 1.0);
    float shininess = mix(256.0, 4.0, rough * rough);
    float spec = pow(max(dot(N, H), 0.0), shininess) * strength * (1.0 - rough * 0.85);
    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    float fre = pow(1.0 - max(dot(N, V), 0.0), 5.0);
    vec3 F = f0 + (1.0 - f0) * fre;
    return ambient * albedo + diffuse + F * spec;
}

void main() {
    vec4 base = texture(u_base, fragUV) * fragAlbedo;
    float roughness = fragMat.x;
    float metallic = fragMat.y;
    if (fragMat.w > 0.5) {
        vec3 mr = texture(u_mr, fragUV).rgb;
        roughness = clamp(mr.g * fragMat.x, 0.04, 1.0);
        metallic = clamp(mr.b * fragMat.y, 0.0, 1.0);
    }
    vec3 color = shade(base.rgb, fragNormal, fragLight.xyz, fragViewPos - fragPos,
                       fragLight.w, fragAmbient, roughness, metallic, fragMat.z);
    outColor = vec4(color, base.a);
}
