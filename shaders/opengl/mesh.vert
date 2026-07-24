#version 330 core
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inColor;
uniform float u_time;
uniform mat4 u_view_proj;
uniform int u_use_view_proj;
out vec3 fragNormal;
out vec3 fragPos;
out vec4 fragColor;
mat4 rotY(float a){float c=cos(a),s=sin(a);return mat4(c,0,s,0, 0,1,0,0, -s,0,c,0, 0,0,0,1);}
mat4 viewT(vec3 t){return mat4(1,0,0,0, 0,1,0,0, 0,0,1,0, t.x,t.y,t.z,1);}
mat4 proj(){float ar=16.0/9.0;return mat4(1.0/ar,0,0,0, 0,1,0,0, 0,0,-1,-1, 0,0,-0.2,0);}
void main(){
  vec4 worldPos;
  if(u_use_view_proj==1){
    worldPos = vec4(inPosition,1.0);
    fragNormal = inNormal;
    gl_Position = u_view_proj * worldPos;
  } else {
    mat4 R = rotY(u_time*0.5);
    worldPos = R * vec4(inPosition,1.0);
    fragNormal = mat3(R)*inNormal;
    gl_Position = proj() * viewT(vec3(0.0,-0.5,-4.0)) * worldPos;
  }
  fragPos = worldPos.xyz;
  fragColor = inColor;
}
