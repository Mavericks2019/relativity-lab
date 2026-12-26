// Camera at the reception event, looking down +Z. Units have c = 1.
uniform vec3 beta, center;
uniform vec2 viewport;
uniform float focal;
const float NEAR = 0.05;
const float FAR = 1000.0;

vec3 simultaneous(vec3 q) {
    // Contract the rest mesh parallel to the motion at fixed camera time.
    float invGamma = sqrt(1.0 - dot(beta, beta));
    return center + q - beta * (dot(beta, q) / (1.0 + invGamma));
}

vec3 toRest(vec3 v) {
    float invGamma = sqrt(1.0 - dot(beta, beta));
    return v + beta * (dot(beta, v) / (invGamma * (1.0 + invGamma)));
}

float delay(vec3 B) {
    // Solve |B - beta*s| = s. Rationalize the root for receding points.
    float k = 1.0 - dot(beta, beta);
    float h = dot(B, beta);
    float b2 = dot(B, B);
    float D = sqrt(h*h + k*b2);
    if (b2 == 0.0) return 0.0;
    return h >= 0.0 ? b2 / (D+h) : (D-h) / k;
}

vec4 clipPosition(vec3 P) {
    return vec4(2.0 * focal * P.xy / viewport,
                ((FAR + NEAR) * P.z - 2.0 * FAR * NEAR) / (FAR - NEAR), P.z);
}

float depthOf(float z) {
    return FAR * (z - NEAR) / ((FAR - NEAR) * z);
}

#ifdef FRAGMENT
vec3 pixelRay() {
    return normalize(vec3(gl_FragCoord.xy - 0.5 * viewport, focal));
}
#endif
