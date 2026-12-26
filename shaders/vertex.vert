layout(location=0) in vec3 q;
out vec3 material;
flat out int id;

void main() {
#ifdef MOTION
    gl_Position = clipPosition(emission(q));
#else
    vec3 B = simultaneous(q);
    gl_Position = clipPosition(B - beta * delay(B));
#endif
    material = q;
    id = gl_VertexID / 3 + 1;
}
