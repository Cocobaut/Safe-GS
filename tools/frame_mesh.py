"""
Bước 3: mesh kín cho từng vật từ khung chặt (pipeline/s3m_mold.py, frame/<vật>.npz gồm cả ruột), kiểm tra kín bằng bảng băm cạnh,
rồi thả vào MuJoCo lên mặt bàn phẳng để đo đứng yên. Cùng một quy tắc cho mọi vật.

  1. Lưới chiếm chỗ của khung (đệm 2 ô) -> làm mịn Gauss sigma = --sigma ô -> marching cubes ở mức 0.5 -> đổi sang mét theo hệ bàn
     (trục z = pháp tuyến bàn, z = 0 là mặt bàn).
  2. Bỏ mảnh rất nhỏ (< --min_part % thể tích); mỗi mảnh còn lại là một mesh.
  3. Kiểm tra kín (cạnh -> số mặt, bảng băm): cạnh biên (1 mặt) = 0, cạnh non-manifold (> 2 mặt) = 0, thể tích > 0;
     đặc trưng Euler V - E + F; số lỗ chui (genus) = 1 - chi / 2 cho mesh kín định hướng được.
  4. MuJoCo: mặt bàn = plane; vật = freejoint + geom mesh (MuJoCo va chạm bằng bao lồi của mesh), mật độ 500 kg/m3, khối lượng / quán tính
     tính từ chính mesh kín; đặt đáy cách bàn 1 mm, chạy 2 s: dời lớn nhất, xoay lớn nhất, lún sâu nhất, vận tốc cuối.
Xuất: <out>/<vật>/part_<k>.obj, report.json, report.md
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, binary_closing, binary_dilation, binary_erosion, label, distance_transform_edt
from skimage.measure import marching_cubes


def read_ply_xyz(path):
    with open(path, "rb") as f:
        props, n = [], 0
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            t = line.split()
            if t[:2] == ["element", "vertex"]:
                n = int(t[2])
            elif t[:1] == ["property"]:
                props.append((t[2], t[1]))
            if line == "end_header":
                break
        tmap = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4"}
        dt = np.dtype([(name, tmap[ty]) for name, ty in props])
        a = np.frombuffer(f.read(n * dt.itemsize), dt, count=n)
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)


def _validate_convex_part(v, f):
    if len(v) < 4 or len(f) < 4 or not np.isfinite(v).all():
        return None
    m = trimesh.Trimesh(v, f, process=True)
    if len(m.faces) < 4:
        return None
    if m.volume < 0:
        m.invert()
    if not np.isfinite(m.volume) or m.volume <= 1e-12:
        return None
    return m


def _extract_halfspaces(cparts, cos_tol=0.995, off_tol=5e-4, max_vert_eps=1e-4):
    """Build verified, deduplicated outward unit planes (n, b) per convex part in sim meters.

    Uses scipy.spatial.ConvexHull(m.vertices).equations so every facet is guaranteed outward-oriented
    (n . v + b <= 0 for all vertices v of the part), then merges coplanar facets conservatively
    (b_merged = -max_v(n_merged . v)) and asserts containment over all part vertices.
    """
    from scipy.spatial import ConvexHull
    ns, bs, pids = [], [], []
    valid_p = 0
    for m in cparts:
        verts = np.asarray(m.vertices, dtype=np.float64)
        if len(verts) < 4 or not np.isfinite(verts).all():
            continue
        try:
            hull = ConvexHull(verts)
        except Exception:
            continue
        eq = np.asarray(hull.equations, dtype=np.float64)  # [F, 4]: n.x + b <= 0
        fn = eq[:, :3]
        fb = eq[:, 3]
        nrm = np.linalg.norm(fn, axis=1, keepdims=True)
        ok = nrm[:, 0] > 1e-10
        fn, fb = fn[ok] / nrm[ok], fb[ok] / nrm[ok, 0]
        # Coplanar deduplication (greedy merge)
        kept_n, kept_b = [], []
        for n_i, b_i in zip(fn, fb):
            merged = False
            for j in range(len(kept_n)):
                if float(kept_n[j] @ n_i) >= cos_tol and abs(kept_b[j] - b_i) <= off_tol:
                    merged = True
                    break
            if not merged:
                # Conservative offset guaranteeing n_i . v + b_i <= 0 for every vertex v
                b_cons = -float(np.max(verts @ n_i))
                kept_n.append(n_i)
                kept_b.append(b_cons)
        if not kept_n:
            continue
        kn = np.asarray(kept_n, dtype=np.float64)
        kb = np.asarray(kept_b, dtype=np.float64)
        # Strict containment verification against every vertex of the part
        max_res = float(np.max(verts @ kn.T + kb[None, :]))
        if max_res > max_vert_eps:
            kb = kb - max_res
        ns.append(kn.astype(np.float32))
        bs.append(kb.astype(np.float32))
        pids.append(np.full(len(kn), valid_p, dtype=np.int32))
        valid_p += 1
    if not ns:
        return np.zeros((0, 3), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
    return np.concatenate(ns, 0), np.concatenate(bs, 0), np.concatenate(pids, 0)


def convex_parts(mesh, threshold, backend="auto", merge_hulls=True, cuacd_ctx=None):
    """GPU CuACD first (arXiv:2609.28731), fallback to CoACD, then single convex_hull."""
    if backend in ("auto", "cuacd"):
        try:
            import cuacd
            v = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
            f = np.ascontiguousarray(mesh.faces, dtype=np.int32)
            lo, hi = v.min(0), v.max(0)
            center = 0.5 * (lo + hi)
            scale = float(np.max(hi - lo))
            if scale > 1e-7:
                v_norm = np.ascontiguousarray((v - center) * (2.0 / scale), dtype=np.float32)
                own_ctx = cuacd_ctx is None
                ctx = cuacd.Context(pool_bytes=1536 * 1024 * 1024) if own_ctx else cuacd_ctx
                try:
                    audit = ctx.check_mesh(v_norm, f)
                    if audit.get("needs_remesh", False) or len(f) > 35000:
                        v_norm, f = ctx.preprocess(v_norm, f, resolution=64)
                    try:
                        raw_parts = ctx.lookahead_decompose(
                            v_norm, f, threshold=float(threshold), width=30, width2=5, depth=2,
                            n_concave_edges=16, merge_hulls=bool(merge_hulls)
                        )
                    except Exception:
                        ctx.heap_compact()
                        v_norm, f = ctx.preprocess(v_norm, f, resolution=32)
                        raw_parts = ctx.lookahead_decompose(
                            v_norm, f, threshold=max(float(threshold) * 1.5, 0.075), width=20, width2=4, depth=2,
                            n_concave_edges=12, merge_hulls=bool(merge_hulls)
                        )
                    ctx.heap_compact()
                finally:
                    if own_ctx:
                        ctx.close()
                out_parts = []
                for _, _, hv, hf in raw_parts:
                    hv_sim = np.asarray(hv, dtype=np.float64) * (scale * 0.5) + center.astype(np.float64)
                    pm = _validate_convex_part(hv_sim, np.asarray(hf, dtype=np.int32))
                    if pm is not None:
                        out_parts.append(pm)
                if out_parts:
                    return out_parts, "cuacd"
                if backend == "cuacd":
                    raise RuntimeError("cuacd returned no valid convex parts")
        except Exception as ex:
            if backend == "cuacd":
                raise
            print(f"[warn] cuacd failed ({ex}); falling back to coacd")
    if backend in ("auto", "coacd"):
        try:
            import coacd
            coacd.set_log_level("error")
            res = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=threshold)
            out_parts = [pm for v, f in res if (pm := _validate_convex_part(v, f)) is not None]
            if out_parts:
                return out_parts, "coacd"
        except Exception as ex:
            if backend == "coacd":
                raise
            print(f"[warn] coacd failed ({ex}); falling back to convex_hull")
    return [mesh.convex_hull], "convex_hull_degraded"


def edge_stats(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    key = e[:, 0].astype(np.int64) * (1 << 32) + e[:, 1]
    u, c = np.unique(key, return_counts=True)
    return len(u), int((c == 1).sum()), int((c > 2).sum())


def mujoco_rest(body_mesh_groups, out_xml, density=500.0, settle_s=2.0):
    """Run MuJoCo rest test with 1 freejoint body per component (each holding all its CuACD convex geoms)."""
    import mujoco
    # Accept either flat list[Path] (legacy) or list[list[Path]] (one group per rigid body)
    if body_mesh_groups and not isinstance(body_mesh_groups[0], (list, tuple)):
        body_mesh_groups = [[p] for p in body_mesh_groups]
    assets_lines, bodies = [], []
    m_idx = 0
    for b_idx, grp in enumerate(body_mesh_groups):
        geoms = []
        for p in grp:
            assets_lines.append(f'<mesh name="m{m_idx}" file="{p.name}"/>')
            geoms.append(f'<geom type="mesh" mesh="m{m_idx}" density="{density}" friction="0.8 0.01 0.001" condim="4" solref="0.002 1"/>')
            m_idx += 1
        bodies.append(f'<body name="b{b_idx}" pos="0 0 0.001"><freejoint/>{"".join(geoms)}</body>')
    n_bodies = len(body_mesh_groups)
    assets = "\n".join(assets_lines)
    meshdir = body_mesh_groups[0][0].parent.as_posix()
    xml = f"""<mujoco><compiler meshdir="{meshdir}" inertiafromgeom="true"/>
<option timestep="0.001" gravity="0 0 -9.81"/>
<asset>{assets}</asset>
<worldbody><geom name="table" type="plane" size="2 2 0.1" friction="0.8 0.01 0.001" solref="0.002 1"/>{''.join(bodies)}</worldbody></mujoco>"""
    out_xml.write_text(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    q0 = d.qpos.copy()
    maxd, maxr, pen = 0.0, 0.0, 0.0
    for _ in range(int(settle_s / m.opt.timestep)):
        mujoco.mj_step(m, d)
        for i in range(n_bodies):
            p, q = d.qpos[7 * i:7 * i + 3], d.qpos[7 * i + 3:7 * i + 7]
            maxd = max(maxd, float(np.linalg.norm(p[:2] - q0[7 * i:7 * i + 2])))
            maxr = max(maxr, float(2 * np.degrees(np.arccos(min(1.0, abs(q[0]))))))
        for c in range(d.ncon):
            pen = max(pen, float(-d.contact[c].dist))
    v = float(np.abs(d.qvel).max()) if len(d.qvel) else 0.0
    return {"mass_kg": [float(m.body_mass[i + 1]) for i in range(n_bodies)], "max_slide_mm": 1000 * maxd,
            "max_rot_deg": maxr, "max_penetration_mm": 1000 * pen, "final_speed": v, "nan": bool(np.isnan(d.qpos).any())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="", help="S3m/frame/*.npz directory")
    ap.add_argument("--hulls", default="", help="opt-in: mask_hull.py output directory (hull_<name>.ply + stats.json)")
    ap.add_argument("--support", default="", help="S3_label/support.json")
    ap.add_argument("--table_plane", default="", help="opt-in: table_plane.json (plane_normal, plane_d)")
    ap.add_argument("--mpu", type=float, default=0.247, help="meters per COLMAP unit (used when --table_plane has no scale)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigma", type=float, default=0.8)
    ap.add_argument("--min_part", type=float, default=2.0)
    ap.add_argument("--close_vox", type=int, default=2, help="bán kính đóng hình thái (ô) để lấp đường hầm nhỏ")
    ap.add_argument("--split_vox", type=int, default=2, help="số ô co để tách mảnh nối bằng cầu mỏng")
    ap.add_argument("--coacd_threshold", type=float, default=0.05)
    ap.add_argument("--acd_backend", default="auto", choices=["auto", "cuacd", "coacd", "hull"],
                    help="convex decomposition backend (auto: CuACD GPU -> CoACD CPU -> convex_hull)")
    ap.add_argument("--merge_hulls", type=int, default=1, help="CuACD merge_hulls (1=on, 0=off)")
    ap.add_argument("--cuacd_pool_mb", type=int, default=1536, help="CuACD GPU memory pool size (MB)")
    ap.add_argument("--no_table_cap", default="", help="comma-separated off-table objects (e.g. gau,cuu) that must NOT be sliced/capped at z=0")
    ap.add_argument("--support_graph", default="", help="graph.json: chỉ thử MuJoCo riêng cho vật do bàn đỡ")
    ap.add_argument("--min_thick_vox", type=float, default=0.0,
                    help="chốt độ dày (cùng quy tắc mọi vật): nếu lõi dày nhất của khung (max khoảng cách EDT tới mặt, ô) < giá trị này "
                         "thì nở khung thêm ceil(thiếu) ô; 0 = tắt. Vật đủ dày không đổi.")
    ap.add_argument("--objects", default="", help="chỉ làm các vật này (phẩy); report.json cũ trong --out được giữ cho vật khác")
    a = ap.parse_args()
    if not a.frames and not a.hulls:
        raise SystemExit("Must pass either --frames (S3m) or --hulls (mask_hull.py)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.support:
        sup = json.loads(Path(a.support).read_text(encoding="utf-8"))
        n_t, d_t, mpu = np.array(sup["table"]["normal"], np.float64), float(sup["table"]["d"]), float(sup["meters_per_unit"])
    elif a.table_plane:
        tp = json.loads(Path(a.table_plane).read_text(encoding="utf-8"))
        n_t, d_t, mpu = np.array(tp["plane_normal"], np.float64), float(tp["plane_d"]), float(a.mpu)
    else:
        raise SystemExit("Must pass either --support or --table_plane")
    n_norm = float(np.linalg.norm(n_t))
    n_t, d_t = n_t / n_norm, d_t / n_norm
    b0 = np.array([1.0, 0, 0]) if abs(n_t[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n_t, b0); e1 /= np.linalg.norm(e1); e2 = np.cross(n_t, e1)
    p0 = -d_t * n_t
    R = np.stack([e1, e2, n_t], 0)                                  # hàng = trục hệ bàn
    parent = {}
    if a.support_graph:
        for p_, cs in json.loads(Path(a.support_graph).read_text()).get("support_children", {}).items():
            for c_ in cs:
                parent[c_] = p_
    rep = json.loads((out / "report.json").read_text()) if a.objects and (out / "report.json").exists() else {}
    only = set(x for x in a.objects.split(",") if x)
    no_cap = set(x.strip() for x in a.no_table_cap.split(",") if x.strip())

    items = []
    if a.frames:
        for f in sorted(Path(a.frames).glob("*.npz")):
            items.append((f.stem, f, "npz"))
    else:
        hdir = Path(a.hulls)
        hstats = json.loads((hdir / "stats.json").read_text(encoding="utf-8")) if (hdir / "stats.json").exists() else {}
        default_vox = float(hstats["voxel_mm"]) / 1000.0 / mpu if "voxel_mm" in hstats else 0.0
        for f in sorted(hdir.glob("hull_*.ply")):
            if f.name in ("hull_objects.ply", "hull_consistency.ply"):
                continue
            nm = f.stem[len("hull_"):]
            ov = hstats.get("objects", {}).get(nm, {}).get("voxel_mm")
            vox_nm = float(ov) / 1000.0 / mpu if ov else default_vox
            items.append((nm, f, ("ply", vox_nm)))

    # Orient table normal upward consistently using all tabletop objects (or all objects if none specified)
    if a.table_plane and items:
        ref_pts = []
        for nm, fp, kd in items:
            if nm in no_cap:
                continue
            pts_ = np.load(fp)["xyz"].astype(np.float64) if kd == "npz" else read_ply_xyz(fp)
            if len(pts_):
                ref_pts.append(pts_[::max(1, len(pts_) // 2000)])
        if not ref_pts:
            pts_ = np.load(items[0][1])["xyz"].astype(np.float64) if items[0][2] == "npz" else read_ply_xyz(items[0][1])
            if len(pts_):
                ref_pts.append(pts_)
        if ref_pts and float(np.median((np.concatenate(ref_pts, 0) - p0) @ n_t)) < 0.0:
            n_t, d_t = -n_t, -d_t
            e2 = -e2
            R = np.stack([e1, e2, n_t], 0)

    (out / "world_to_sim.json").write_text(json.dumps({
        "R": R.tolist(), "p0": p0.tolist(), "meters_per_unit": mpu,
        "table_normal": n_t.tolist(), "table_d": float(d_t),
    }, indent=2), encoding="utf-8")

    shared_cuacd_ctx = None
    if a.acd_backend in ("auto", "cuacd"):
        try:
            import cuacd
            shared_cuacd_ctx = cuacd.Context(pool_bytes=int(a.cuacd_pool_mb) * 1024 * 1024)
        except Exception as ex:
            if a.acd_backend == "cuacd":
                raise
            print(f"[warn] could not init shared cuacd.Context ({ex})")

    for n, f, kind in items:
        if only and n not in only:
            continue
        if kind == "npz":
            z = np.load(f)
            X, vox = z["xyz"].astype(np.float64), float(z["voxel"])
        else:
            X = read_ply_xyz(f)
            vox = kind[1]
            if vox <= 0 and len(X) > 10:
                dx = np.diff(np.unique(np.round(X[:, 0], 5)))
                vox = float(np.min(dx[dx > 0.5 * np.median(dx)]))
        if len(X) < 30:
            rep[n] = {"skipped": "khung qua nho"}
            continue
        lo = X.min(0) - 2 * vox
        ijk = np.round((X - lo) / vox).astype(int)
        grid = np.zeros(ijk.max(0) + 3, np.float32)
        grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = 1
        grid = grid > 0
        n_raw = int(grid.sum())
        # (a) lấp đường hầm nhỏ (genus giả): đóng hình thái với cầu bán kính --close_vox ô; lỗ thật lớn hơn (quai cốc) vẫn còn
        r = a.close_vox
        zz, yy, xx = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
        ball = (xx ** 2 + yy ** 2 + zz ** 2) <= r * r
        grid = np.pad(grid, r + 1)
        grid = binary_closing(grid, ball)[r + 1:-(r + 1), r + 1:-(r + 1), r + 1:-(r + 1)]
        guard = 0
        if a.min_thick_vox > 0:
            core = float(distance_transform_edt(np.pad(grid, 1)).max())
            if core < a.min_thick_vox:
                guard = int(np.ceil(a.min_thick_vox - core))
                g2 = np.pad(grid, guard + 1)
                zz, yy, xx = np.mgrid[-guard:guard + 1, -guard:guard + 1, -guard:guard + 1]
                grid = binary_dilation(g2, (xx ** 2 + yy ** 2 + zz ** 2) <= guard * guard)
                lo = lo - (guard + 1) * vox
        # (b) tách mảnh nối bằng cầu mỏng: co --split_vox ô, đánh nhãn, giữ mảnh >= min_part %; trả voxel gốc về mảnh gần nhất
        er = binary_erosion(grid, iterations=a.split_vox) if a.split_vox > 0 else grid
        lab_, nl = label(er)
        sizes = np.bincount(lab_.ravel())[1:] if nl else np.zeros(0)
        big = [i + 1 for i, sz in enumerate(sizes) if sz >= a.min_part / 100 * sizes.sum()] if nl else []
        comps = []
        if len(big) > 1:
            seed = np.isin(lab_, big)
            _, ind = distance_transform_edt(~seed, return_indices=True)
            near = lab_[ind[0], ind[1], ind[2]]
            for b in big:
                comps.append(grid & (near == b))
        else:
            comps = [grid]
        meshes = []
        for cg in comps:
            sm = gaussian_filter(cg.astype(np.float32), a.sigma)
            if sm.max() < 0.5:
                continue
            verts, faces, _, _ = marching_cubes(sm, 0.5)
            Pw = lo + verts * vox
            Pt = ((Pw - p0) @ R.T) * mpu
            m_ = trimesh.Trimesh(Pt, faces[:, ::-1], process=True)
            if m_.volume < 0:
                m_.invert()
            meshes.append(m_)
        if not meshes:
            rep[n] = {"skipped": "khung qua mong sau lam min"}
            continue
        resting = (n not in no_cap) and bool(min(m_.vertices[:, 2].min() for m_ in meshes) > -0.02)
        parts = []
        for m_ in meshes:
            # khoá phẳng đáy: vật đặt trên bàn thì cắt phẳng ở z = 0 và đóng nắp
            if resting and m_.vertices[:, 2].min() < 0.0:
                m_ = m_.slice_plane([0, 0, 0], [0, 0, 1], cap=True)
            parts += m_.split(only_watertight=False)
        vols = np.array([abs(p.volume) for p in parts])
        keep = [p for p, v in zip(parts, vols) if v >= a.min_part / 100 * vols.sum()]
        od = out / n
        od.mkdir(exist_ok=True)
        info = {"rests_on_table_mesh": resting, "support_parent": parent.get(n, "?"), "voxel_cm": vox * mpu * 100,
                "voxels_raw": n_raw, "voxels_after_close": int(grid.sum()), "thick_guard_dilate_vox": guard, "split_components": len(comps),
                "parts_total": len(parts), "parts_kept": len(keep), "parts": []}
        paths = []
        for k, pm in enumerate(keep):
            V, F = pm.vertices, pm.faces
            E, nb, nnm = edge_stats(F)
            chi = len(V) - E + len(F)
            wt = nb == 0 and nnm == 0
            pi = {"vertices": int(len(V)), "faces": int(len(F)), "boundary_edges": nb, "nonmanifold_edges": nnm,
                  "euler": int(chi), "genus": (1 - chi / 2) if wt else None, "watertight_edgehash": bool(wt),
                  "watertight_trimesh": bool(pm.is_watertight), "volume_cm3": float(pm.volume * 1e6),
                  "convex_hull_cm3": float(pm.convex_hull.volume * 1e6), "bbox_cm": (pm.extents * 100).round(1).tolist(),
                  "bottom_z_mm": float(V[:, 2].min() * 1000)}
            pm.export(od / f"scene_part_{k}.obj")                          # đúng vị trí trong cảnh (hệ bàn, mét)
            cparts, acd_used = convex_parts(pm, a.coacd_threshold, backend=a.acd_backend, merge_hulls=bool(a.merge_hulls), cuacd_ctx=shared_cuacd_ctx)
            pi["acd_backend"] = acd_used
            pi["coacd_parts"] = len(cparts)
            pi["coacd_volume_cm3"] = float(sum(c.volume for c in cparts) * 1e6)
            coll_paths = []
            for j, c in enumerate(cparts):
                cp = od / f"coll_{k}_{j}.obj"
                c.export(cp)
                # Also export z-shifted copy for MuJoCo rest test (named rest_coll_* so scene_lift.py glob coll_*.obj never mixes them)
                c2 = c.copy()
                c2.apply_translation([0, 0, -V[:, 2].min()])
                cp2 = od / f"rest_coll_{k}_{j}.obj"
                c2.export(cp2)
                coll_paths.append(cp2)
            # Export outward unit half-space planes for differentiable L_bound(CuACD) in 3DGS training
            pn, pb, ppid = _extract_halfspaces(cparts)
            np.savez(od / f"convex_planes_{k}.npz", normals=pn, offsets=pb, part_ids=ppid,
                     R=R.astype(np.float32), p0=p0.astype(np.float32), mpu=np.float32(mpu))
            p = od / f"part_{k}.obj"
            pm2 = pm.copy()
            pm2.apply_translation([0, 0, -V[:, 2].min()])               # đặt đáy lên z = 0 cho thử MuJoCo riêng
            pm2.export(p)
            paths.append((p, coll_paths))
            info["parts"].append(pi)
        run_mj = (resting and parent.get(n) == "TABLE") or (resting and not a.support_graph)
        if run_mj and paths:
            try:
                body_groups = [cps for _, cps in paths if cps]
                info["mujoco_rest"] = mujoco_rest(body_groups, od / "rest.xml")
            except Exception as ex:
                info["mujoco_rest"] = {"error": str(ex)[:300]}
        else:
            info["mujoco_rest"] = {"skipped": f"khong thu rieng tren ban (vat do: {parent.get(n, '?')}, dat tren ban: {resting})"}
        rep[n] = info
        print(n, json.dumps({k: v for k, v in info.items() if k != "parts"}), [(q["watertight_edgehash"], q["euler"], round(q["volume_cm3"], 1)) for q in info["parts"]])
    if shared_cuacd_ctx is not None:
        shared_cuacd_ctx.close()
    (out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    L = ["# Mesh kin tu khung chat", "", "| vat | manh | kin (canh bien / non-manifold) | Euler | genus | the tich cm3 | bao loi cm3 | MuJoCo truot mm / xoay do / lun mm |",
         "|---|---|---|---|---|---|---|---|"]
    for n, r in rep.items():
        if "parts" not in r:
            L.append(f"| {n} | - | {r.get('skipped')} | | | | | |")
            continue
        mj = r["mujoco_rest"]
        mjs = ("loi" if "error" in mj else mj["skipped"] if "skipped" in mj
               else f"{mj['max_slide_mm']:.2f} / {mj['max_rot_deg']:.2f} / {mj['max_penetration_mm']:.2f}")
        for k, q in enumerate(r["parts"]):
            L.append(f"| {n} | {k} | {'co' if q['watertight_edgehash'] else 'KHONG'} ({q['boundary_edges']} / {q['nonmanifold_edges']}) | {q['euler']} | "
                     f"{q['genus']} | {q['volume_cm3']:.1f} | {q['convex_hull_cm3']:.1f} | {mjs if k == 0 else ''} |")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
