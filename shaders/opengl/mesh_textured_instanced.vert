#version 330 core

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec3 instancePos;

uniform float u_time;

out vec3 fragNormal;
out vec3 fragPos;
out vec2 fragUV;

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

void main() {
    vec3 position = inPosition * 0.2;
    mat4 view = getViewMatrix(vec3(0.0, 2.0, -20.0));
    float angle = u_time * 0.5;
    mat4 rotationY = getRotationMatrixY(angle);

    mat4 translation = mat4(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        instancePos.x, instancePos.y, instancePos.z, 1.0
    );

    mat4 projection = getProjectionMatrix();
    vec4 worldPos = translation * rotationY * vec4(position, 1.0);
    fragPos = worldPos.xyz;
    fragNormal = mat3(rotationY) * inNormal;
    fragUV = inUV;
    gl_Position = projection * view * worldPos;
}
