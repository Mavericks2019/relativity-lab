"""Re-evaluate every flagged 1080p pixel of the rotation study with CPU roots."""
import csv
from pathlib import Path

import moderngl
import numpy as np

from independent_rotation import Case, cpu_reference
from meshes import mesh
from renderer import Renderer, Target
from rotation_study import cube


def audit(source, output):
    with source.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "curved"]
    size = int(rows[0]["width"]), int(rows[0]["height"])
    ctx = moderngl.create_standalone_context(require=450)
    renderer = Renderer(ctx)
    target = Target(ctx, size)
    records = []
    try:
        for r in rows:
            count = int(r["xor_px"]) + int(r["common_over_1e_3"])
            if not count:
                continue
            case = Case(r["scene"], r["axis"], float(r["omega"]), float(r["time"]))
            if case.scene == "cube":
                level = round(np.log(int(r["triangles"])/12)/np.log(4))
                tris = cube(level)
            else:
                tris = mesh(case.scene)
            assert len(tris) == int(r["triangles"])
            renderer.set_mesh(tris, case.scene)
            view = renderer.view("spin", case.omega, case.time, axis=case.axis)
            renderer.render(target, view, "curved")
            a = target.read()
            renderer.render(target, view, "ray")
            b = target.read()
            both = (a[...,3]>0) & (b[...,3]>0)
            xor = (a[...,3]>0) ^ (b[...,3]>0)
            mask = xor.copy()
            mask[both] = np.linalg.norm(a[both,:3]-b[both,:3], axis=1) > 1e-3
            pixels = np.argwhere(mask)
            if len(pixels) != count:
                raise ValueError("Results differ from the study. Rerun rotation_study.py first.")
            ref, layers, _, _ = cpu_reference(case, tris, size, pixels)
            for k, (y,x) in enumerate(pixels):
                item = dict(scene=r["scene"], triangles=r["triangles"], pose=r["pose"],
                            angle_deg=r["angle_deg"], x=x, y_from_bottom=y,
                            reason="coverage" if xor[y,x] else "position", cpu_layers=layers[k],
                            cpu_z=ref[k,3])
                for name, hit in (("curved",a[y,x]), ("ray",b[y,x])):
                    item[name+"_z"] = hit[3]
                    item[name+"_xyz_error"] = (np.linalg.norm(hit[:3]-ref[k,:3])
                                               if hit[3] > 0 and layers[k] else "")
                records.append(item)
    finally:
        target.release()
        renderer.release()
        ctx.release()
    fields = ("scene triangles pose angle_deg x y_from_bottom reason cpu_layers cpu_z "
              "curved_z curved_xyz_error ray_z ray_xyz_error").split()
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Audited {len(records)} flagged pixels in {len(rows)} frames.")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    audit(root/"rotation-study.csv", root/"rotation-outliers.csv")
