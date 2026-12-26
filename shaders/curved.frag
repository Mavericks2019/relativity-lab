flat in vec3 edgeA, edgeB, edgeC;
flat in vec4 plane;
flat in float faceID;

layout(location = 0) out vec4 hit;
layout(location = 1) out float face;

void main() {
    // A pixel's effective ray in rest coordinates is nonlinear in screen
    // coordinates, so these three edge tests follow the curved silhouette.
    vec3 d = pixelRay();
    vec3 q = toRest(d + beta);
    vec3 edges = vec3(dot(edgeA, q), dot(edgeB, q), dot(edgeC, q));
    if (any(lessThan(edges, vec3(0.0)))) discard;

    // An independent plane equation avoids summing nearly cancelling
    // coefficients of tiny faces. Keep q unnormalized to recover light time.
    float denom = dot(plane.xyz, q);
    if (denom <= 0.0) discard;
    float s = plane.w / denom;
    float z = s * d.z;
    if (z < NEAR || z >= FAR) discard;
    gl_FragDepth = depthOf(z);
    hit = vec4(s * q - toRest(center), z);
    face = faceID;
}
