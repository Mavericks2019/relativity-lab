// Rest-frame primary rays. Compiled after common.glsl.
layout(location = 0) out vec4 hit;
layout(location = 1) out float face;

struct Node {
    vec3 lo;
    int first;
    vec3 hi;
    int endOrEscape;
};
struct Triangle { vec4 a, b, c; }; // a.w is the original face ID
layout(std430, binding = 0) readonly buffer Boxes { Node nodes[]; };
layout(std430, binding = 1) readonly buffer Faces { Triangle triangles[]; };

bool overlaps(Node node, vec3 origin, vec3 invDir, float nearS, float farS) {
    vec3 a = (node.lo - origin) * invDir;
    vec3 b = (node.hi - origin) * invDir;
    vec3 lo = min(a, b), hi = max(a, b);
    return max(max(lo.x, lo.y), max(lo.z, nearS)) <=
           min(min(hi.x, hi.y), min(hi.z, farS));
}

// Shear into ray space (Woop et al.), mapping the ray to (0,0,s).
// The largest direction component is the divisor, even for grazing rays.
mat3 raySpace(vec3 dir) {
    vec3 x = vec3(1, 0, 0), y = vec3(0, 1, 0), z = vec3(0, 0, 1);
    vec3 d = abs(dir);
    if (d.x > d.z && d.x > d.y) {
        x = vec3(0, 0, 1);
        z = vec3(1, 0, 0);
    } else if (d.y > d.z) {
        y = vec3(0, 0, 1);
        z = vec3(0, 1, 0);
    }
    z /= dot(z, dir);
    return transpose(mat3(x - dot(x, dir) * z, y - dot(y, dir) * z, z));
}

float intersectTriangle(Triangle tri, vec3 origin, mat3 basis) {
    vec3 a = basis * (tri.a.xyz - origin);
    vec3 b = basis * (tri.b.xyz - origin);
    vec3 c = basis * (tri.c.xyz - origin);
    // Prevent contraction to FMA so opposite orientations of the same
    // edge have opposite signs. Include both sides of surface triangles.
    precise vec3 e = vec3(b.x*c.y - b.y*c.x, c.x*a.y - c.y*a.x, a.x*b.y - a.y*b.x);
    if (any(lessThan(e, vec3(0))) && any(greaterThan(e, vec3(0)))) return -1.0;
    float det = e.x + e.y + e.z;
    return det == 0.0 ? -1.0 : dot(e, vec3(a.z, b.z, c.z)) / det;
}

void main() {
    // B = center + contract(q) = s * (d + beta).
    // Keep dir unnormalized so s remains the camera-frame light travel time.
    vec3 d = pixelRay();
    vec3 origin = toRest(-center);
    vec3 dir = toRest(d + beta);
    vec3 invDir = mix(1.0 / dir, vec3(1e30), equal(dir, vec3(0)));
    mat3 basis = raySpace(dir);
    float nearS = NEAR / d.z, closest = FAR / d.z;
    face = 0.0;
    int i = 0;
    while (i < nodes.length()) {
        Node node = nodes[i++];
        if (!overlaps(node, origin, invDir, nearS, closest)) {
            if (node.endOrEscape < 0) i = -node.endOrEscape;
            continue;
        }
        // A negative limit skips this loop on internal nodes.
        for (int j = node.first; j < node.endOrEscape; ++j) {
            Triangle tri = triangles[j];
            float s = intersectTriangle(tri, origin, basis);
            if (s >= nearS && s < closest) {
                closest = s;
                face = tri.a.w;
            }
        }
    }
    hit = face == 0.0 ? vec4(0) : vec4(origin + closest * dir, closest * d.z);
}
