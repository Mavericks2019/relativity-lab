// One conservative candidate strip per moving triangle. The source
// vertex shader passes unmodified material-space positions.
layout(triangles) in;
#ifdef SIX_POINT_HULL
layout(triangle_strip, max_vertices=8) out;
#else
layout(triangle_strip, max_vertices=4) out;
#endif
flat out vec3 A, B, C;
flat out vec2 times;
flat out float originalID;

// At every lab time the entire face is within radius r of its material
// centroid m's trajectory. Translations/rotations preserve that radius,
// and the space derivative of the Born map has magnitude at most one.
// Both |p_m(reception-s)| +/- r - s decrease, since the speed is sublight.
vec2 faceTimes(vec3 m, float r) {
    vec2 l=lightRange.xx, h=lightRange.yy;
    for (int i=0; i<11; ++i) {
        vec2 s=0.5*(h+l);
        vec2 bound=vec2(length(labPoint(m,reception-s.x))-r,
                        length(labPoint(m,reception-s.y))+r);
        bvec2 past=greaterThan(bound,s);
        l=mix(l,s,past);
        h=mix(s,h,past);
    }
    return vec2(l.x-0.0001,h.y+0.0001);
}

#ifdef DIRECT_TRIANGLE_TIMES
// Directly contract the light-time interval against the actual triangle.
// At a past light-cone radius s, the triangle is intersected iff
//   d_min(s) <= s <= d_max(s).
// Coordinate acceleration is a translation, so the three edge vectors and
// their plane normal are constant while the triangle moves along X.
vec3 directSegmentClosest(vec3 p, vec3 e) {
    float ee=dot(e,e);
    return p + e*clamp(-dot(p,e)/max(ee,1e-30),0.0,1.0);
}

vec3 directClosest(vec3 a, vec3 b, vec3 c, vec3 off) {
    vec3 A=a+off, B=b+off, C=c+off;
    vec3 ab=b-a, bc=c-b, ca=a-c;
    vec3 nr=cross(ab,c-a);
    float nn=dot(nr,nr);
    vec3 best=directSegmentClosest(A,ab);
    vec3 q=directSegmentClosest(B,bc);
    if (dot(q,q)<dot(best,best)) best=q;
    q=directSegmentClosest(C,ca);
    if (dot(q,q)<dot(best,best)) best=q;
    if (nn>1e-20) {
        vec3 n=nr*inversesqrt(nn);
        vec3 foot=n*dot(n,A);
        float s0=dot(n,cross(ab,foot-A));
        float s1=dot(n,cross(bc,foot-B));
        float s2=dot(n,cross(ca,foot-C));
        if (min(s0,min(s1,s2))>=-1e-7*sqrt(nn)) best=foot;
    }
    return best;
}

vec3 directFarthest(vec3 a, vec3 b, vec3 c, vec3 off) {
    vec3 A=a+off, B=b+off, C=c+off;
    vec3 best=dot(A,A)>dot(B,B)?A:B;
    return dot(best,best)>dot(C,C)?best:C;
}

vec3 directOffset(float s) {
    float u=reception-s;
    return center+vec3(0.5*rate*u*u,0.0,0.0);
}

vec2 directTriangleTimes(vec3 a, vec3 b, vec3 c) {
    // lightRange is only a broad, object-level causal bracket. The two
    // equations below use the actual face and remove the sphere radius from
    // the per-face contraction.
    vec2 l=lightRange.xx, h=lightRange.yy;
    for (int i=0;i<12;++i) {
        vec2 s=0.5*(l+h);
        vec3 nearPoint=directClosest(a,b,c,directOffset(s.x));
        vec3 farPoint=directFarthest(a,b,c,directOffset(s.y));
        bvec2 past=greaterThan(vec2(dot(nearPoint,nearPoint),
                                    dot(farPoint,farPoint)),s*s);
        l=mix(l,s,past);
        h=mix(s,h,past);
    }
    return vec2(l.x-0.0001,h.y+0.0001);
}
#endif

vec2 lower, upper;

#ifdef INTERPOLATION_BOUND
void includePoint(vec3 p);
// A generic candidate bound from the linear-interpolation remainder.  The
// world-space acceleration bound is uniform over this face and time window.
// The eight corners around each endpoint vertex form a cube containing the
// error ball, so their convex hull covers every point between the two poses.
float interpolationError(vec3 a, vec3 b, vec3 c, vec2 epochs) {
    float dt=abs(epochs.y-epochs.x);
    float M;
#if MOTION == 1
    M=abs(rate);
#elif MOTION == 2
    float r0=abs(1.0+rate*a.x);
    float r1=abs(1.0+rate*b.x);
    float r2=abs(1.0+rate*c.x);
    float minR=max(min(r0,min(r1,r2)),1e-4);
    M=abs(rate)/minR;
#else
    float ra=length(cross(axis,a));
    float rb=length(cross(axis,b));
    float rc=length(cross(axis,c));
    float rmax=max(ra,max(rb,rc));
    M=rate*rate*rmax;
#ifdef BOOST
    // A boost can amplify the rest-frame displacement. Use a conservative
    // gamma factor before the final projective candidate calculation.
    float invGamma=sqrt(max(1e-4,1.0-dot(beta,beta)));
    // The light-cone parameter used by cameraPosition also varies with the
    // endpoint perturbation, so one extra gamma factor keeps the projected
    // bound conservative near a boost.
    M/=(invGamma*invGamma);
#endif
#endif
    float eps=0.125*M*dt*dt;
#if MOTION == 2
    // Born acceleration also bends a material edge at a common epoch because
    // labPoint is nonlinear in q.x. Bound that spatial interpolation error
    // with the second q.x derivative over the whole face.
    float qWidth=max(a.x,max(b.x,c.x))-min(a.x,min(b.x,c.x));
    float umax=max(abs(epochs.x),abs(epochs.y));
    float spatialK=abs(rate)*pow(abs(rate*umax),2.0)/(minR*minR*minR);
    eps+=0.125*spatialK*qWidth*qWidth;
#endif
    return eps;
}

void includeCube(vec3 p, float eps) {
    for (int i=0;i<8;++i) {
        vec3 sign=vec3((i&1)==0 ? -1.0 : 1.0,
                       (i&2)==0 ? -1.0 : 1.0,
                       (i&4)==0 ? -1.0 : 1.0);
        includePoint(p+eps*sign);
    }
}

void includeInterpolatedFace(vec3 a, vec3 b, vec3 c, vec2 epochs) {
    float eps=interpolationError(a,b,c,epochs);
    for (int i=0;i<3;++i) {
        vec3 q=i==0 ? a : (i==1 ? b : c);
        includeCube(labPoint(q,epochs.x),eps);
        includeCube(labPoint(q,epochs.y),eps);
    }
}
#endif

void projectControl(vec3 p) {
    if (p.z <= NEAR) {
        lower=vec2(-1); upper=vec2(1);
    } else {
        vec2 xy=p.xy/p.z*(2.0*focal/viewport);
        lower=min(lower,xy);
        upper=max(upper,xy);
    }
}

void includePoint(vec3 p) {
#ifdef BOOST
    // The boost contains |p|. Bound it between a single supporting plane
    // and the affine interpolation of lengths of the arc control points.
    projectControl(cameraPosition(p, length(p)));
    projectControl(cameraPosition(p, dot(normalize(center),p)));
#else
    projectControl(p);
#endif
}

void emitCandidate(vec2 xy, vec2 bounds) {
    // Geometry outputs are undefined after each EmitVertex().
    A=gl_in[0].gl_Position.xyz;
    B=gl_in[1].gl_Position.xyz;
    C=gl_in[2].gl_Position.xyz;
    originalID=float(gl_PrimitiveIDIn+1);
    times=bounds;
    gl_Position=vec4(xy,0,1);
    EmitVertex();
}

#ifdef SIX_POINT_HULL
// Pure X translation preserves projected y. Each vertex sweeps a horizontal
// segment. Negating the right endpoint lets both sides use the same min tests.
vec3 projectedRow(vec3 q, vec2 epochs) {
    vec3 left=labPoint(q,epochs.x), right=labPoint(q,epochs.y);
    return vec3(left.x,-right.x,left.y)*(2.0*focal/viewport.xxy)/left.z;
}

void orderByY(inout vec3 a, inout vec3 b) {
    if (a.z>b.z) { vec3 tmp=a; a=b; b=tmp; }
}

// Pad each boundary by a quarter pixel in both axes. The outside tip occurs
// twice, once shifted down with the lower edges and once up with the upper.
vec2 paddedVertex(vec3 x, vec3 y, int index, float side, vec2 pad) {
    int tip=x.x<=min(x.y,x.z) ? 0 : (x.y<=x.z ? 1 : 2);
    int i=index>tip ? index-1 : index;
    return vec2(side*(x[i]-pad.x), y[i]+(index>tip ? pad.y : -pad.y));
}

void emitHull(vec3 bottom, vec3 middle, vec3 top, vec2 bounds) {
    // At the middle y the hull extends at least as far as the chord linking
    // the two outer rows. Handle a horizontal triangle edge on either end.
    float fraction=(middle.z-bottom.z)/(top.z-bottom.z);
    middle.xy=min(middle.xy,mix(bottom.xy,top.xy,fraction));
    if (middle.z==bottom.z) bottom.xy=middle.xy;
    if (middle.z==top.z) top.xy=middle.xy;
    vec3 left=vec3(bottom.x,middle.x,top.x);
    vec3 right=vec3(bottom.y,middle.y,top.y);
    vec3 y=vec3(bottom.z,middle.z,top.z);
    vec2 pad=0.5/viewport;
    if (min(min(left.x,left.y),left.z)>1.+pad.x ||
        min(min(right.x,right.y),right.z)>1.+pad.x ||
        bottom.z>1.+pad.y || top.z< -1.-pad.y) return;
    for (int i=0;i<4;++i) {
        emitCandidate(paddedVertex(left,y,i,1.,pad),bounds);
        emitCandidate(paddedVertex(right,y,i,-1.,pad),bounds);
    }
    EndPrimitive();
}
#endif

void main() {
    vec3 a=gl_in[0].gl_Position.xyz;
    vec3 b=gl_in[1].gl_Position.xyz;
    vec3 c=gl_in[2].gl_Position.xyz;
    vec3 m=(a+b+c)/3.0;
    float r=max(length(m-a),max(length(m-b),length(m-c)));
#ifdef WHOLE_OBJECT_INTERVAL
    // Benchmark ablation only: skip per-face time contraction.
    vec2 bounds=lightRange;
#elif defined(DIRECT_TRIANGLE_TIMES) && (MOTION == 1)
    vec2 bounds=directTriangleTimes(a,b,c);
#else
    vec2 bounds=faceTimes(m,r);
#endif
    vec2 u=reception-bounds;
    lower=vec2(1); upper=vec2(-1);
#ifdef INTERPOLATION_BOUND
    // Bound the deviation from the chord joining the two common-time
    // snapshots by M * dt^2 / 8, then project the expanded endpoint poses.
    includeInterpolatedFace(a,b,c,u);
#else
#if MOTION == 3
    // Each vertex arc lies in the triangle spanned by its endpoints and
    // the tangent intersection. Split long arcs; do not subdivide the mesh.
    int pieces=max(1,int(ceil(abs(rate*(u.x-u.y))/2.1)));
    float stepAngle=rate*(u.y-u.x)/float(pieces);
    float tangentFactor=1.0/cos(0.5*stepAngle);
    for (int i=0;i<3;++i) {
        vec3 v=gl_in[i].gl_Position.xyz;
        vec3 along=axis*dot(axis,v);
        vec3 p=spin(v,rate*u.x);
        includePoint(center+p);
        for (int j=0;j<pieces;++j) {
            vec3 next=spin(v,rate*u.x+float(j+1)*stepAngle);
            // Mid-arc direction times secant, using the endpoint sum.
            includePoint(center+along+(0.5*tangentFactor*tangentFactor)*(p+next-2.0*along));
            includePoint(center+next);
            p=next;
        }
    }
#else
    // The extremal displacements occur at the largest and smallest |u|.
    // The latter is zero if the face reverses direction within this interval.
    float minAbsU=abs(clamp(0.0,u.y,u.x)), maxAbsU=max(abs(u.x),abs(u.y));
    vec2 epochs=rate>0.0 ? vec2(minAbsU,maxAbsU) : vec2(maxAbsU,minAbsU);
#ifdef SIX_POINT_HULL
    // Every intermediate translation is between these two poses. Positive
    // depth keeps the projected sweep in the hull of the six projected points.
    if (min(min(a.z,b.z),c.z)+center.z>NEAR) {
        vec3 bottom=projectedRow(a,epochs);
        vec3 middle=projectedRow(b,epochs);
        vec3 top=projectedRow(c,epochs);
        orderByY(bottom,middle);
        orderByY(middle,top);
        orderByY(bottom,middle);
        if (top.z>bottom.z) {
            emitHull(bottom,middle,top,bounds);
            return;
        }
    }
    // Near-plane crossings and flat projections use the rectangle fallback.
#endif
    // y/z is unchanged. The displaced x is monotone in original x and
    // monotone in |u| for either sign of acceleration. Bound both ratios
    // with the enclosing box at the extreme values of |u|.
    vec3 qmin=min(a,min(b,c)), qmax=max(a,max(b,c));
    vec3 pmin=labPoint(qmin,epochs.x);
    vec3 pmax=labPoint(qmax,epochs.y);
    includePoint(pmin);
    includePoint(vec3(pmin.xy,pmax.z));
    includePoint(pmax);
    includePoint(vec3(pmax.xy,pmin.z));
#endif
#endif
    lower=max(vec2(-1),lower-0.5/viewport);
    upper=min(vec2(1),upper+0.5/viewport);
    if (any(greaterThanEqual(lower,upper))) return;
    for (int corner=0;corner<4;++corner) {
        emitCandidate(vec2((corner&1)==0 ? lower.x : upper.x,
                           (corner&2)==0 ? lower.y : upper.y),bounds);
    }
    EndPrimitive();
}
