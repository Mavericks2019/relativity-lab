// MOTION 1: lab-frame constant acceleration. 2: Born-rigid translation.
// 3: steady rotation. The motion epoch u=0 is D time units before the
// central photon's arrival. Its reference position is center=(0,0,D).
uniform vec3 axis;
uniform float reception, rate;
uniform vec2 lightRange;

// For a translating rotor, all intersections take place in the inertial
// frame of the axle. An X boost preserves camera depth and pixel ordering.
vec3 cameraPosition(vec3 p, float s) {
#ifdef BOOST
    return toRest(p-beta*s);
#else
    return p;
#endif
}

#ifdef FRAGMENT
vec3 motionRay() {
#ifdef BOOST
    return normalize(toRest(pixelRay()+beta));
#else
    return pixelRay();
#endif
}
#endif

vec3 spin(vec3 q, float theta) {
    vec3 along = axis*dot(axis,q);
    return along + (q-along)*cos(theta) + cross(axis,q)*sin(theta);
}

vec3 labPoint(vec3 q, float u) {
#if MOTION == 1
    q.x += 0.5*rate*u*u;
#elif MOTION == 2
    // Rationalized difference of the two radii, valid for either sign.
    float r = 1.0+rate*q.x;
    q.x += rate*u*u/(sqrt(r*r+(rate*u)*(rate*u))+r);
#else
    q = spin(q,rate*u);
#endif
    return q+center;
}

vec3 materialPoint(vec3 d, float s) {
    vec3 q = s*d-center;
    float u = reception-s;
#if MOTION == 1
    q.x -= 0.5*rate*u*u;
#elif MOTION == 2
    float r = 1.0+rate*q.x;
    q.x = (2.0*q.x+rate*(q.x*q.x-u*u))/(1.0+sqrt(max(0.0,r*r-(rate*u)*(rate*u))));
#else
    q = spin(q,-rate*u);
#endif
    return q;
}

// Forward transform for the vertex and tessellation paths. Emission from
// a sub-light material point has exactly one solution in lightRange.
vec3 emission(vec3 q) {
#if MOTION == 2
    // x + k*s = K,  s^2 = x^2 + y^2 + z^2. Choose the physical branch.
    vec3 p = q+center;
    float k = rate*reception;
    float K = p.x+0.5*rate*(dot(p,p)+reception*reception);
    float d2 = dot(p.yz,p.yz);
    float D = sqrt(max(0.0, K*K+(1.0-k*k)*d2));
    float s = k*K>=0.0 ? (K*K+d2)/(D+k*K) : (D-k*K)/(1.0-k*k);
    return labPoint(q, reception-s);
#else
    float lo = lightRange.x, hi = lightRange.y;
    float s = clamp(length(center+q),lo,hi);
    // Newton, safeguarded by bisection in case a step overshoots.
    for (int i=0; i<20; ++i) {
        float u = reception-s;
        vec3 p = labPoint(q,u);
        float r = length(p);
        float f = r-s;
        if (abs(f)<5e-7 || hi-lo<1e-6) return cameraPosition(p,r);
        if (f>0.0) lo=s; else hi=s;
#if MOTION == 1
        float radial = rate*u*p.x/r;
#else
        float radial = rate*dot(p,cross(axis,p-center))/r;
#endif
        float nextS = s + f/(1.0+radial);
        s = nextS>lo && nextS<hi ? nextS : 0.5*(lo+hi);
    }
    vec3 p = labPoint(q, reception-s);
    return cameraPosition(p,length(p));
#endif
}
