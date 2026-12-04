"""Generate the convex hull of every UR5 collision mesh (models/ur5/collision_hulls.npz).

MuJoCo and PyBullet collide meshes as convex hulls, so path planning and clearance metrics use the same hulls.
Run in robotics-ur5-bench (needs scipy):  python3 tools/generate_collision_hulls.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.collision import read_stl_triangles  # noqa: E402

model = Path(__file__).resolve().parents[1] / "models/ur5"
out = {}
for stl in sorted(model.glob("*.stl")):
    v = np.unique(read_stl_triangles(stl).reshape(-1, 3), axis=0)
    h = ConvexHull(v)
    tris = v[h.simplices]
    # orient every triangle outward (normal away from the hull centroid)
    c = v[h.vertices].mean(axis=0)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    flip = ((tris[:, 0] - c) * n).sum(1) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    out[stl.name] = tris
    print(f"{stl.name}: {len(v)} vertices -> hull {len(tris)} triangles, volume {h.volume * 1e6:.0f} cm^3")
np.savez_compressed(model / "collision_hulls.npz", **out)
