layout(location=0) in vec3 q;
void main() {
    gl_Position = vec4(q, 1.0);
}
