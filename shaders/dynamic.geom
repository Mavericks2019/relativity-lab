// One conservative candidate rectangle per moving triangle. The source
// vertex shader passes unmodified material-space positions.
layout(triangles) in;
layout(triangle_strip, max_vertices=4) out;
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

vec2 lower, upper;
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

void main() {
    vec3 a=gl_in[0].gl_Position.xyz;
    vec3 b=gl_in[1].gl_Position.xyz;
    vec3 c=gl_in[2].gl_Position.xyz;
    vec3 m=(a+b+c)/3.0;
    float r=max(length(m-a),max(length(m-b),length(m-c)));
#ifdef WHOLE_OBJECT_INTERVAL
    // Benchmark ablation only: skip per-face time contraction.
    vec2 bounds=lightRange;
#else
    vec2 bounds=faceTimes(m,r);
#endif
    vec2 u=reception-bounds;
    lower=vec2(1); upper=vec2(-1);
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
    // y/z is unchanged. The displaced x is monotone in original x and
    // monotone in |u| for either sign of acceleration. Bound both ratios
    // with the enclosing box at the extreme values of |u|.
    vec3 qmin=min(a,min(b,c)), qmax=max(a,max(b,c));
    float small=abs(clamp(0.0,u.y,u.x)), large=max(abs(u.x),abs(u.y));
    vec3 pmin=labPoint(qmin,rate>0.0 ? small : large);
    vec3 pmax=labPoint(qmax,rate>0.0 ? large : small);
    includePoint(pmin);
    includePoint(vec3(pmin.xy,pmax.z));
    includePoint(pmax);
    includePoint(vec3(pmax.xy,pmin.z));
#endif
    lower=max(vec2(-1),lower-0.5/viewport);
    upper=min(vec2(1),upper+0.5/viewport);
    if (any(greaterThanEqual(lower,upper))) return;
    for (int corner=0;corner<4;++corner) {
        A=a; B=b; C=c;
        originalID=float(gl_PrimitiveIDIn+1);
        times=bounds;
        gl_Position=vec4((corner&1)==0 ? lower.x : upper.x,
                         (corner&2)==0 ? lower.y : upper.y,0,1);
        EmitVertex();
    }
    EndPrimitive();
}
