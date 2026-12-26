// One conservative screen rectangle per original triangle, four strip vertices.
layout(location = 0) in vec3 a;
layout(location = 1) in vec3 b;
layout(location = 2) in vec3 c;

flat out vec3 edgeA, edgeB, edgeC;
flat out vec4 plane;
flat out float faceID;

// Equivalent to cross(p + offset, q + offset). Using the midpoint and
// difference keeps small edges accurate and reverses sign on shared edges.
vec3 edgeNormal(vec3 p, vec3 q, vec3 offset) {
    precise vec3 e = cross(offset + 0.5 * (p + q), q - p);
    return e;
}

void main() {
    // In rest coordinates the observer is at -offset. The three edge
    // planes bound a cone of directions, with either winding accepted.
    vec3 offset = toRest(center);
    vec3 n = cross(b - a, c - a);
    float det = dot(n, a + offset);
    float side = sign(det);
    edgeA = side * edgeNormal(b, c, offset);
    edgeB = side * edgeNormal(c, a, offset);
    edgeC = side * edgeNormal(a, b, offset);
    plane = vec4(side * n, abs(det));
    faceID = float(gl_InstanceID + 1);

    vec3 A = simultaneous(a), B = simultaneous(b), C = simultaneous(c);
    vec3 P = A - beta * delay(A);
    vec3 Q = B - beta * delay(B);
    vec3 R = C - beta * delay(C);

    // delay(X) is convex and homogeneous. Its tangent g.X at the centroid
    // bounds it below, while linear interpolation of vertex delays bounds
    // it above. The entire curved patch lies in the hull of these six points.
    vec3 M = (A + B + C) / 3.0;
    float s = delay(M);
    vec3 H = M - beta * s;
    vec3 g = H / max(s + dot(beta, H), 1e-30);
    vec3 U = A - beta * dot(g, A);
    vec3 V = B - beta * dot(g, B);
    vec3 W = C - beta * dot(g, C);

    float loZ = min(min(min(P.z, Q.z), R.z), min(min(U.z, V.z), W.z));
    float hiZ = max(max(max(P.z, Q.z), R.z), max(max(U.z, V.z), W.z));
    if (det == 0.0 || hiZ < NEAR || loZ > FAR) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    // A hull crossing the near plane uses the whole viewport as a fallback.
    vec2 lo = vec2(-1), hi = vec2(1);
    if (loZ >= NEAR) {
        vec2 p = P.xy / P.z, q = Q.xy / Q.z, r = R.xy / R.z;
        vec2 u = U.xy / U.z, v = V.xy / V.z, w = W.xy / W.z;
        vec2 lower = min(min(min(p, q), r), min(min(u, v), w));
        vec2 upper = max(max(max(p, q), r), max(max(u, v), w));
        // Allow for rounding and the rasterizer's subpixel grid.
        lo = (lower * focal - 0.25) * (2.0 / viewport);
        hi = (upper * focal + 0.25) * (2.0 / viewport);
    }
    vec2 corner = vec2((gl_VertexID & 1) == 0 ? lo.x : hi.x,
                       (gl_VertexID & 2) == 0 ? lo.y : hi.y);
    gl_Position = vec4(corner, 0.0, 1.0);
}
