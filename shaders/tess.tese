layout(triangles, equal_spacing, ccw) in;
out vec3 material;
flat out int id;

void main() {
    // Interpolate BEFORE finding emission events. Interpolating three events
    // first would just reproduce the flat triangle, regardless of level.
    precise vec3 q = gl_TessCoord.x * gl_in[0].gl_Position.xyz
                   + gl_TessCoord.y * gl_in[1].gl_Position.xyz
                   + gl_TessCoord.z * gl_in[2].gl_Position.xyz;
#ifdef MOTION
    gl_Position = clipPosition(emission(q));
#else
    vec3 B = simultaneous(q);
    gl_Position = clipPosition(B - beta * delay(B));
#endif
    material = q;
    id = gl_PrimitiveID + 1;
}
