#version 330 core
in vec3 fragNormal; in vec3 fragPos; in vec2 fragUV;
out vec4 outColor;
void main(){
  vec3 n=normalize(fragNormal);
  float diff=max(dot(n,normalize(vec3(0.3,1.0,0.2))),0.0);
  vec3 water=vec3(0.1,0.35,0.7)*(0.4+0.6*diff);
  outColor=vec4(water,0.9);
}
