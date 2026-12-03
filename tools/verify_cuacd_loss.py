"""
Verification suite for CuACD half-space export and tools/cuacd_loss.py on GPU.

Tests:
  1. Containment audit: every vertex of every coll_0_*.obj satisfies n.v + b <= 1e-5 m.
  2. Synthetic 2-part seam test: ellipsoid bridging internal cut plane has loss == 0;
     ellipsoid poking outside exterior boundary has loss > 0 and exact shrinking gradient.
  3. Finite-difference gradient check on scaling & rotation (detached center & opacity).
  4. Real teatime_napkin 3DGS benchmark: speed (ms/iter), peak VRAM, and 50-step
     2-sigma ellipsoid protrusion reduction on removed_object_id44.ply.
"""
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import trimesh

from cuacd_loss import CuACDPlanes, _to_torch


def read_3dgs_ply(path: Path):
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
    xyz = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float32)
    scale = np.exp(np.stack([a["scale_0"], a["scale_1"], a["scale_2"]], 1).astype(np.float32))
    rot = np.stack([a["rot_0"], a["rot_1"], a["rot_2"], a["rot_3"]], 1).astype(np.float32)
    opa = 1.0 / (1.0 + np.exp(-a["opacity"].astype(np.float32)))
    return xyz, scale, rot, opa


def test_1_containment(mesh_dir: Path):
    npz = np.load(mesh_dir / "convex_planes_0.npz")
    n_all, b_all, pids = npz["normals"], npz["offsets"], npz["part_ids"]
    worst, n_viol = -1e9, 0
    for pid in np.unique(pids):
        m = pids == pid
        coll = trimesh.load(mesh_dir / f"coll_0_{int(pid)}.obj", force="mesh", process=False)
        v = np.asarray(coll.vertices, dtype=np.float64)
        res = v @ n_all[m].astype(np.float64).T + b_all[m].astype(np.float64)[None, :]
        worst = max(worst, float(res.max()))
        n_viol += int((res.max(axis=0) > 1e-5).sum())
    print(f"[TEST 1] Containment audit: parts={len(np.unique(pids))}, planes={len(n_all)}, "
          f"violations(>10um)={n_viol}, worst_res={worst*1000:.6f} mm")
    assert n_viol == 0, f"Found {n_viol} plane containment violations!"


def test_2_seam_and_grad(device: str):
    # Two adjacent unit cubes: [0,1]^3 and [1,2]x[0,1]^2 sharing internal seam x=1
    def cube_planes(x0, x1):
        n = np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]], np.float32)
        b = np.array([x0, -x1, 0.0, -1.0, 0.0, -1.0], np.float32)
        return n, b
    n0, b0 = cube_planes(0.0, 1.0)
    n1, b1 = cube_planes(1.0, 2.0)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "convex_planes_0.npz"
        np.savez(p, normals=np.concatenate([n0, n1], 0), offsets=np.concatenate([b0, b1], 0),
                 part_ids=np.array([0]*6 + [1]*6, np.int32),
                 R=np.eye(3, dtype=np.float32), p0=np.zeros(3, dtype=np.float32), mpu=np.float32(1.0))
        cp = CuACDPlanes([p], device=device)

    # Case A: elongated ellipsoid bridging internal seam x=1 (x in [0.6, 1.4]) -> MUST have 0 loss
    xyz_a = torch.tensor([[1.0, 0.5, 0.5]], device=device, requires_grad=True)
    sc_a = torch.tensor([[0.20, 0.05, 0.05]], device=device, requires_grad=True)  # 2*0.2 = 0.4 -> [0.6, 1.4]
    qt_a = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, requires_grad=True)
    op_a = torch.tensor([0.9], device=device, requires_grad=True)
    la = cp.ellipsoid_loss(xyz_a, sc_a, qt_a, op_a, kappa=2.0, slack_cm=0.0, beta_cm=0.25)
    assert float(la.item()) == 0.0, f"Seam crossing falsely penalized: {la.item()}"

    # Case B: ellipsoid poking outside x=2.0 (center x=1.8, 2*0.2=0.4 -> x=2.2)
    xyz_b = torch.tensor([[1.8, 0.5, 0.5]], device=device, requires_grad=True)
    sc_b = torch.tensor([[0.20, 0.05, 0.05]], device=device, requires_grad=True)
    qt_b = torch.tensor([[0.99, 0.05, 0.10, 0.08]], device=device, requires_grad=True)
    op_b = torch.tensor([0.9], device=device, requires_grad=True)
    lb = cp.ellipsoid_loss(xyz_b, sc_b, qt_b, op_b, kappa=2.0, slack_cm=0.0, beta_cm=0.25)
    lb.backward()
    assert lb.item() > 0.0, "Exterior protrusion was not penalized!"
    assert xyz_b.grad is None, "Center should be detached in L_ellip_cuacd!"
    assert op_b.grad is None, "Opacity should be detached in L_ellip_cuacd!"
    assert sc_b.grad[0, 0].item() > 0.0, "Scale gradient should shrink protruding axis!"

    # Finite-difference check on sc_b[0,0] and qt_b[0,2]
    eps = 1e-4
    with torch.no_grad():
        sc_p = sc_b.detach().clone(); sc_p[0, 0] += eps
        sc_m = sc_b.detach().clone(); sc_m[0, 0] -= eps
        fd_s = (cp.ellipsoid_loss(xyz_b.detach(), sc_p, qt_b.detach(), op_b.detach(), kappa=2.0, slack_cm=0.0, beta_cm=0.25)
                - cp.ellipsoid_loss(xyz_b.detach(), sc_m, qt_b.detach(), op_b.detach(), kappa=2.0, slack_cm=0.0, beta_cm=0.25)).item() / (2 * eps)
        qt_p = qt_b.detach().clone(); qt_p[0, 2] += eps
        qt_m = qt_b.detach().clone(); qt_m[0, 2] -= eps
        fd_q = (cp.ellipsoid_loss(xyz_b.detach(), sc_b.detach(), qt_p, op_b.detach(), kappa=2.0, slack_cm=0.0, beta_cm=0.25)
                - cp.ellipsoid_loss(xyz_b.detach(), sc_b.detach(), qt_m, op_b.detach(), kappa=2.0, slack_cm=0.0, beta_cm=0.25)).item() / (2 * eps)
    rel_s = abs(sc_b.grad[0, 0].item() - fd_s) / max(abs(fd_s), 1e-6)
    rel_q = abs(qt_b.grad[0, 2].item() - fd_q) / max(abs(fd_q), 1e-6)
    print(f"[TEST 2] Seam test PASS (seam_loss=0.0, ext_loss={lb.item():.4f}); "
          f"FD grad rel_err: scale={rel_s:.2e}, quat={rel_q:.2e}")
    assert rel_s < 1e-2 and rel_q < 1e-2, f"FD mismatch: scale={rel_s}, quat={rel_q}"


def test_3_napkin_benchmark(mesh_dir: Path, gs_ply: Path, device: str):
    cp = CuACDPlanes([mesh_dir / "convex_planes_0.npz"], device=device)
    xyz_np, sc_np, qt_np, op_np = read_3dgs_ply(gs_ply)
    xyz = _to_torch(xyz_np, torch.float32, device)
    log_sc = torch.log(_to_torch(sc_np, torch.float32, device).clamp(min=1e-6)).detach().requires_grad_(True)
    qt = _to_torch(qt_np, torch.float32, device).detach().requires_grad_(True)
    op = _to_torch(op_np, torch.float32, device)

    # Warmup + timing (forward + backward)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        l = cp.ellipsoid_loss(xyz, torch.exp(log_sc), qt, op, kappa=2.0, slack_cm=0.125, beta_cm=0.25)
        l.backward()
        log_sc.grad = None; qt.grad = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        l = cp.ellipsoid_loss(xyz, torch.exp(log_sc), qt, op, kappa=2.0, slack_cm=0.125, beta_cm=0.25)
        l.backward()
        log_sc.grad = None; qt.grad = None
    torch.cuda.synchronize()
    ms_iter = (time.perf_counter() - t0) * 1000.0 / iters
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    # 50-step mini-opt on real napkin Gaussians
    opt = torch.optim.Adam([log_sc, qt], lr=0.02)
    l_init = float(cp.ellipsoid_loss(xyz, torch.exp(log_sc), qt, op, kappa=2.0, slack_cm=0.125, beta_cm=0.25).item())
    for _ in range(50):
        opt.zero_grad()
        l = cp.ellipsoid_loss(xyz, torch.exp(log_sc), qt, op, kappa=2.0, slack_cm=0.125, beta_cm=0.25)
        l.backward()
        opt.step()
    l_final = float(cp.ellipsoid_loss(xyz, torch.exp(log_sc), qt, op, kappa=2.0, slack_cm=0.125, beta_cm=0.25).item())
    red_pct = 100.0 * (1.0 - l_final / max(l_init, 1e-12))
    print(f"[TEST 3] Napkin 3DGS ({len(xyz)} pts, {cp.num_parts} parts, {cp.total_planes} planes): "
          f"fwd+bwd={ms_iter:.2f} ms/iter, peak_VRAM={peak_mb:.1f} MB, "
          f"L_ellip: {l_init:.5f} -> {l_final:.5f} (-{red_pct:.1f}%)")


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mdir = Path("outputs/LERF/ours/teatime_napkin/mesh_cuacd/napkin")
    gply = Path("outputs/LERF/ours/teatime_napkin/step8_removal_virtual_cam/2_object_removal/removed_object_id44.ply")
    test_1_containment(mdir)
    test_2_seam_and_grad(dev)
    test_3_napkin_benchmark(mdir, gply, dev)
    print("ALL VERIFICATION CHECKS PASSED.")
