#version 330 core

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

uniform float u_time;

out vec3 fragNormal;
out vec3 fragPos;
out vec2 fragUV;

const float PI = 3.14159265359;

mat4 getProjectionMatrix() {
    float aspectRatio = 16.0 / 9.0;
    return mat4(
        1.0 / aspectRatio, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, -1.0, -1.0,
        0.0, 0.0, -0.2, 0.0
    );
}

mat4 getViewMatrix(vec3 translation) {
    return mat4(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        translation.x, translation.y, translation.z, 1.0
    );
}

mat4 getRotationMatrixY(float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return mat4(
        c, 0.0, s, 0.0,
        0.0, 1.0, 0.0, 0.0,
        -s, 0.0, c, 0.0,
        0.0, 0.0, 0.0, 1.0
    );
}

mat4 getRotationMatrixX(float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return mat4(
        1.0, 0.0, 0.0, 0.0,
        0.0, c, -s, 0.0,
        0.0, s, c, 0.0,
        0.0, 0.0, 0.0, 1.0
    );
}

void main() {
    mat4 view = getViewMatrix(vec3(0.0, -0.5, -4.0));
    float angle = u_time * 0.5;
    mat4 rotationY = getRotationMatrixY(angle);
    mat4 rotationX = getRotationMatrixX(PI);

    mat4 projection = getProjectionMatrix();
    vec4 worldPos = rotationY * rotationX * vec4(inPosition, 1.0);
    fragPos = worldPos.xyz;
    fragNormal = mat3(rotationY * rotationX) * inNormal;
    fragUV = inUV;
    gl_Position = projection * view * worldPos;
}
