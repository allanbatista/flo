#version 330 core

uniform float u_time;

out vec3 fragNormal;
out vec3 fragPos;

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
    vec3 positions[24] = vec3[24](
        vec3(-0.5, -0.5,  0.5),
        vec3( 0.5, -0.5,  0.5),
        vec3( 0.5,  0.5,  0.5),
        vec3(-0.5,  0.5,  0.5),
        vec3( 0.5, -0.5, -0.5),
        vec3(-0.5, -0.5, -0.5),
        vec3(-0.5,  0.5, -0.5),
        vec3( 0.5,  0.5, -0.5),
        vec3(-0.5,  0.5,  0.5),
        vec3( 0.5,  0.5,  0.5),
        vec3( 0.5,  0.5, -0.5),
        vec3(-0.5,  0.5, -0.5),
        vec3(-0.5, -0.5, -0.5),
        vec3( 0.5, -0.5, -0.5),
        vec3( 0.5, -0.5,  0.5),
        vec3(-0.5, -0.5,  0.5),
        vec3( 0.5, -0.5,  0.5),
        vec3( 0.5, -0.5, -0.5),
        vec3( 0.5,  0.5, -0.5),
        vec3( 0.5,  0.5,  0.5),
        vec3(-0.5, -0.5, -0.5),
        vec3(-0.5, -0.5,  0.5),
        vec3(-0.5,  0.5,  0.5),
        vec3(-0.5,  0.5, -0.5)
    );

    vec3 normals[6] = vec3[6](
        vec3( 0.0,  0.0,  1.0),
        vec3( 0.0,  0.0, -1.0),
        vec3( 0.0,  1.0,  0.0),
        vec3( 0.0, -1.0,  0.0),
        vec3( 1.0,  0.0,  0.0),
        vec3(-1.0,  0.0,  0.0)
    );

    uint indices[36] = uint[36](
        0u, 2u, 1u, 0u, 3u, 2u,
        4u, 6u, 5u, 4u, 7u, 6u,
        8u, 10u, 9u, 8u, 11u, 10u,
        12u, 14u, 13u, 12u, 15u, 14u,
        16u, 18u, 17u, 16u, 19u, 18u,
        20u, 22u, 21u, 20u, 23u, 22u
    );

    uint vertexIndex = indices[uint(gl_VertexID)];
    vec3 position = positions[vertexIndex];
    fragNormal = normals[vertexIndex / 4u];

    mat4 view = getViewMatrix(vec3(0.0, 0.0, -3.0));

    float angle = u_time + 0.785398;
    mat4 rotationY = getRotationMatrixY(angle);

    angle = u_time * 0.7 + 0.5236;
    mat4 rotationX = getRotationMatrixX(angle);

    mat4 projection = getProjectionMatrix();

    vec4 worldPos = rotationX * rotationY * vec4(position, 1.0);
    fragPos = worldPos.xyz;
    fragNormal = mat3(rotationX * rotationY) * fragNormal;

    gl_Position = projection * view * worldPos;
}
