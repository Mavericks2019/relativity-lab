flat in vec3 A, B, C;
flat in vec2 times;
flat in float originalID;
layout(location=0) out vec4 hit;
layout(location=1) out float face;

void main() {
    vec3 d=motionRay(), q;
    float lo=max(NEAR/d.z,times.x);
    float hi=min(FAR/d.z,times.y);
    if (lo>hi) discard;
    float s=hitTriangle(d,A,B,C,lo,hi,q);
    if (s<0.0) discard;
    float z=s*d.z;
    hit=vec4(q,z);
    face=originalID;
    gl_FragDepth=depthOf(z);
}
