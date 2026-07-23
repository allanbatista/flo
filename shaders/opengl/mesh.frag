#version 330 core
in vec3 fragNormal; in vec3 fragPos; in vec4 fragColor;
out vec4 outColor;
void main(){
  vec3 n=normalize(fragNormal);
  float diff=max(dot(n,normalize(vec3(0.5,1.0,0.8))),0.0);
  vec3 col=(vec3(0.3,0.2,0.3)+vec3(0.8,0.3,0.4)*diff)*fragColor.rgb;
  outColor=vec4(col,fragColor.a);
}
