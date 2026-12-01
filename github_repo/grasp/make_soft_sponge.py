"""
make_soft_sponge.py — builds a tetrahedral volume mesh of the sponge for PyBullet's
deformable (FEM) solver.  PyBullet cannot simulate an STL surface, it needs tets.

Input : assets/sponge_rigid/meshes/Sponge_rigid_model.stl   (read only, NOT modified)
Output: assets/sponge_soft/sponge_soft.vtk  (simulation tets)  +  sponge_soft.obj (surface)

Method: fill the STL's bounding box with a regular lattice, keep cells whose centre is
inside the STL (ray casting), split each kept cell into 6 tets (Kuhn split, always conforming).
The mesh is centred on the origin, so basePosition == sponge centre (matches how
PyBullet places the rigid URDF, whose frame sits at its centre of mass).

Usage: python make_soft_sponge.py [cell_size_m]     (default 0.008)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)
import os
import sys
import numpy as np

STL = os.path.join(paths.ASSETS, "sponge_rigid", "meshes", "Sponge_rigid_model.stl")
OUT_DIR = os.path.join(paths.ASSETS, "sponge_soft")


def read_binary_stl(path, scale=0.001):
    b = open(path, "rb").read()
    n = int(np.frombuffer(b[80:84], dtype=np.uint32)[0])
    d = np.frombuffer(b[84:84 + 50 * n],
                      dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return d["v"].astype(np.float64) * scale            # (n, 3, 3)


def inside(points, tris, axes=((1, 0, 0), (0, 1, 0), (0, 0, 1))):
    """Majority vote of ray-cast parity along 3 axes (robust to rays hitting edges)."""
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    votes = np.zeros(len(points), int)
    for ax in axes:
        dvec = np.array(ax, float) + np.array([1e-4, 2e-4, 3e-4])   # tiny skew avoids edge hits
        h = np.cross(dvec, e2)
        a = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(a) > 1e-12
        f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
        for k, p in enumerate(points):
            s = p - v0
            u = f * np.einsum("ij,ij->i", s, h)
            q = np.cross(s, e1)
            v = f * (q @ dvec)
            t = f * np.einsum("ij,ij->i", e2, q)
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
            votes[k] += hit.sum() % 2
    return votes >= 2


def main(cell=0.008):
    tris = read_binary_stl(STL)
    verts = tris.reshape(-1, 3)
    lo, hi = verts.min(0), verts.max(0)
    centre = (lo + hi) / 2.0
    tris = tris - centre                                 # centre on origin
    lo, hi = lo - centre, hi - centre
    n = np.maximum(np.round((hi - lo) / cell).astype(int), 1)   # cells per axis
    step = (hi - lo) / n
    print(f"STL size {hi - lo} -> lattice {n} cells of {step * 1000} mm")

    idx = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    centres = lo + (idx + 0.5) * step
    keep = idx[inside(centres, tris)]
    print(f"cells kept {len(keep)} / {len(idx)}")

    # Kuhn split of a unit cube into 6 tets along diagonal 0->7 (corner bit order x,y,z)
    kuhn = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]
    corner = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])
    node_id, nodes, tets = {}, [], []

    def nid(ijk):
        k = tuple(ijk)
        if k not in node_id:
            node_id[k] = len(nodes)
            nodes.append(lo + np.array(k) * step)
        return node_id[k]

    for c in keep:
        ids = [nid(c + corner[i]) for i in range(8)]
        for t in kuhn:
            tets.append([ids[i] for i in t])
    nodes, tets = np.array(nodes), np.array(tets)

    # fix orientation so every tet has positive volume
    a, b, c, d = (nodes[tets[:, i]] for i in range(4))
    vol = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0
    flip = vol < 0
    tets[flip, 1], tets[flip, 2] = tets[flip, 2].copy(), tets[flip, 1].copy()
    print(f"nodes {len(nodes)} tets {len(tets)} volume {np.abs(vol).sum() * 1e6:.1f} cm^3")

    # surface = faces used by exactly one tet
    faces = {}
    for t in tets:
        for f in ((t[0], t[2], t[1]), (t[0], t[1], t[3]), (t[0], t[3], t[2]), (t[1], t[2], t[3])):
            faces.setdefault(tuple(sorted(f)), []).append(f)
    surf = [v[0] for v in faces.values() if len(v) == 1]

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "sponge_soft.vtk"), "w") as fh:
        fh.write("# vtk DataFile Version 2.0\nsponge_soft\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        fh.write(f"POINTS {len(nodes)} float\n")
        for p in nodes:
            fh.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        fh.write(f"CELLS {len(tets)} {5 * len(tets)}\n")
        for t in tets:
            fh.write(f"4 {t[0]} {t[1]} {t[2]} {t[3]}\n")
        fh.write(f"CELL_TYPES {len(tets)}\n")
        fh.write("10\n" * len(tets))
    with open(os.path.join(OUT_DIR, "sponge_soft.obj"), "w") as fh:
        for p in nodes:
            fh.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for f in surf:
            fh.write(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}\n")
    print("wrote", OUT_DIR)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.008)
