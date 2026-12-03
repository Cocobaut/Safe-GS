"""
Differentiable CuACD Polyhedral-Union Losses for 3D Gaussian Splatting (Safe-GS).

Consumes deduplicated, verified outward half-spaces exported by tools/frame_mesh.py
(convex_planes_*.npz: normals, offsets, part_ids, R, p0, mpu).

Implements two losses designed via multi-agent peer review:
  1. L_bound_cuacd  : Analytical polyhedral-union center containment (Huber-smoothed).
  2. L_ellip_cuacd  : Seam-free anisotropic 6-endpoint k-sigma ellipsoid containment
                      with detached center & opacity (gives pure scale/rotation gradients
                      without opacity-killing PSNR drops, and zero seam bias across
                      internal CuACD cut planes between adjacent convex parts).

Two-stage GPU evaluation:
  - Stage 1 (no_grad): exact sphere upper-bound broad-phase skips interior Gaussians.
  - Stage 2 (autograd): evaluates exact union residual only on active boundary/exterior splats.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


_NP_TO_TORCH = {
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float64): torch.float64,
    np.dtype(np.int32): torch.int32,
    np.dtype(np.int64): torch.int64,
}


def _to_torch(arr: np.ndarray, dtype: torch.dtype, device: str) -> torch.Tensor:
    a = np.ascontiguousarray(arr)
    if dtype == torch.float32:
        a = a.astype(np.float32, copy=False)
    elif dtype == torch.int32:
        a = a.astype(np.int32, copy=False)
    elif dtype == torch.int64:
        a = a.astype(np.int64, copy=False)
    t = torch.frombuffer(bytearray(a.tobytes()), dtype=_NP_TO_TORCH[a.dtype]).reshape(a.shape)
    return t.to(device)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Normalized (w, x, y, z) quaternions [N, 4] -> rotation matrices [N, 3, 3] (columns = local axes)."""
    q = F.normalize(q, dim=-1, eps=1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)


def _huber_pos(u: torch.Tensor, beta: float) -> torch.Tensor:
    """Smooth quadratic-to-linear penalty on positive excess u >= 0 (matches cm scale)."""
    if beta <= 0.0:
        return u
    return F.smooth_l1_loss(u, torch.zeros_like(u), beta=float(beta), reduction="none")


class CuACDPlanes:
    """Packed GPU half-spaces of a single object's CuACD convex-part union in COLMAP world coords."""

    def __init__(self, npz_paths: List[Path], device: str = "cuda"):
        self.device = device
        parts_n: List[np.ndarray] = []
        parts_b: List[np.ndarray] = []
        mpu_val = None

        for pth in sorted(npz_paths):
            z = np.load(pth)
            n_sim = np.asarray(z["normals"], dtype=np.float64)   # [F, 3], unit outward in sim meters
            b_sim = np.asarray(z["offsets"], dtype=np.float64)   # [F], sim meters
            pids = np.asarray(z["part_ids"], dtype=np.int32)
            R = np.asarray(z["R"], dtype=np.float64)             # [3, 3], rows = sim axes in world
            p0 = np.asarray(z["p0"], dtype=np.float64)           # [3], world origin on table
            mpu = float(z["mpu"])
            mpu_val = mpu if mpu_val is None else mpu_val
            if len(n_sim) == 0:
                continue
            # Algebraic equivalence:
            #   y_sim = mpu * (x_w - p0) @ R.T
            #   n_sim . y_sim + b_sim = mpu * ( (n_sim @ R) . x_w + (b_sim / mpu - (n_sim @ R) . p0) )
            n_w = n_sim @ R                                      # [F, 3], still unit length
            b_w = b_sim / mpu - (n_w * p0[None, :]).sum(axis=1)  # [F], world units
            for pid in np.unique(pids):
                m = pids == pid
                if m.any():
                    parts_n.append(n_w[m].astype(np.float32))
                    parts_b.append(b_w[m].astype(np.float32))

        if not parts_n:
            raise ValueError(f"No valid convex planes found in {npz_paths}")

        self.mpu = float(mpu_val)
        self.num_parts = len(parts_n)
        self.max_faces = max(len(a) for a in parts_n)
        self.total_planes = sum(len(a) for a in parts_n)

        N_pad = np.zeros((self.num_parts, self.max_faces, 3), dtype=np.float32)
        # Pad unused slots with -1e6 (NEVER -inf, which produces 0 * inf = NaN in backward)
        B_pad = np.full((self.num_parts, self.max_faces), -1e6, dtype=np.float32)
        for i, (pn, pb) in enumerate(zip(parts_n, parts_b)):
            k = len(pn)
            N_pad[i, :k] = pn
            B_pad[i, :k] = pb

        self.normals_w = _to_torch(N_pad, torch.float32, device)          # [P, F, 3]
        self.offsets_w = _to_torch(B_pad, torch.float32, device)          # [P, F]
        self._nf_flat = self.normals_w.reshape(-1, 3).transpose(0, 1).contiguous()  # [3, P*F]
        self._bf_flat = self.offsets_w.reshape(1, -1).contiguous()                  # [1, P*F]

    def signed_residual_m(self, xyz_w: torch.Tensor, chunk_size: int = 4096) -> torch.Tensor:
        """Exact polyhedral-union signed residual g_0(x) in meters (<= 0 inside any part, > 0 outside).

        Uses exact winner-plane recomputation: finds winning (part*, face*) in no_grad chunks
        and differentiates only through the single active half-space per point (identical
        subgradient to full amax/amin, ~20x faster and ~50x lower VRAM).
        """
        n = xyz_w.shape[0]
        if n == 0:
            return torch.zeros(0, device=xyz_w.device, dtype=xyz_w.dtype)
        with torch.no_grad():
            win_p_list, win_f_list = [], []
            x_det = xyz_w.detach()
            for s in range(0, n, chunk_size):
                x = x_det[s:s + chunk_size]
                d = (x @ self._nf_flat + self._bf_flat).view(-1, self.num_parts, self.max_faces)
                max_vals, arg_f = d.max(dim=-1)          # [B, P]
                _, arg_p = max_vals.min(dim=-1)          # [B]
                win_f = arg_f.gather(1, arg_p.unsqueeze(1)).squeeze(1)
                win_p_list.append(arg_p)
                win_f_list.append(win_f)
            win_p = torch.cat(win_p_list, dim=0)
            win_f = torch.cat(win_f_list, dim=0)
        n_win = self.normals_w[win_p, win_f]             # [N, 3]
        b_win = self.offsets_w[win_p, win_f]             # [N]
        return ((xyz_w * n_win).sum(dim=-1) + b_win) * self.mpu

    def center_loss(
        self,
        xyz_w: torch.Tensor,
        opacity: torch.Tensor,
        slack_cm: float = 0.125,
        beta_cm: float = 0.25,
    ) -> torch.Tensor:
        """L_bound_cuacd: Huber-smoothed polyhedral-union center containment loss (cm scale)."""
        if xyz_w.shape[0] == 0:
            return xyz_w.new_zeros(())
        g0_cm = self.signed_residual_m(xyz_w) * 100.0
        excess = F.relu(g0_cm - float(slack_cm))
        pen = _huber_pos(excess, beta_cm)
        return (opacity.reshape(-1) * pen).mean()

    def ellipsoid_loss(
        self,
        xyz_w: torch.Tensor,
        scaling_w: torch.Tensor,
        quat_w: torch.Tensor,
        opacity: torch.Tensor,
        kappa: float = 2.0,
        slack_cm: float = 0.125,
        beta_cm: float = 0.25,
        detach_center: bool = True,
        detach_opacity: bool = True,
        interior_only: bool = True,
        max_samples: int = 0,
    ) -> torch.Tensor:
        """
        L_ellip_cuacd: Seam-free 6-endpoint k-sigma ellipsoid containment loss.

        Stage 1 (no_grad): exact sphere upper bound filters out deep-interior Gaussians.
        Stage 2 (autograd): evaluates 6 endpoints mu +/- kappa * s_a * q_a against the
                            exact CuACD polyhedral union g_0(.).
        """
        n_total = xyz_w.shape[0]
        if n_total == 0:
            return xyz_w.new_zeros(())

        slack_m = float(slack_cm) / 100.0
        with torch.no_grad():
            g0_c = self.signed_residual_m(xyz_w)                                    # [N] meters
            s_max_m = scaling_w.amax(dim=-1) * self.mpu                             # [N] meters
            # Exact conservative sphere upper bound: if g0_c + kappa*s_max <= slack_m,
            # NO point on the k-sigma ellipsoid can violate the union by > slack_m.
            active = (g0_c + float(kappa) * s_max_m) > slack_m
            if interior_only:
                active = active & (g0_c <= slack_m)
            act_idx = active.nonzero(as_tuple=False).squeeze(-1)
            if max_samples > 0 and act_idx.numel() > max_samples:
                perm = torch.randperm(act_idx.numel(), device=act_idx.device)[:max_samples]
                act_idx = act_idx[perm]

        if act_idx.numel() == 0:
            return xyz_w.new_zeros(())

        mu = xyz_w[act_idx]
        if detach_center:
            mu = mu.detach()
        sc = scaling_w[act_idx]                                                     # [A, 3]
        qt = quat_w[act_idx]                                                        # [A, 4]
        op = opacity.reshape(-1)[act_idx]
        if detach_opacity:
            op = op.detach()

        R_g = quat_to_rotmat(qt)                                                    # [A, 3, 3], cols = axes
        # Offsets along 3 principal axes: [A, 3, 3] where axis dim=1 is a in {0,1,2}
        axes_scaled = R_g.transpose(1, 2) * (float(kappa) * sc.unsqueeze(-1))       # [A, 3, 3]
        pts_6 = torch.cat([mu.unsqueeze(1) + axes_scaled, mu.unsqueeze(1) - axes_scaled], dim=1)  # [A, 6, 3]
        g0_6_cm = self.signed_residual_m(pts_6.reshape(-1, 3)).view(-1, 6) * 100.0  # [A, 6]
        excess = F.relu(g0_6_cm - float(slack_cm))
        pen = _huber_pos(excess, beta_cm).mean(dim=-1)                              # [A]
        # Normalize by total eligible splats (or active cap ratio) so loss scale stays invariant
        denom = float(n_total) if (max_samples <= 0 or active.sum().item() <= max_samples) else (
            float(n_total) * float(act_idx.numel()) / max(float(active.sum().item()), 1.0)
        )
        return (op * pen).sum() / max(denom, 1.0)

    def opacity_outside_loss(
        self,
        xyz_w: torch.Tensor,
        opacity: torch.Tensor,
        slack_cm: float = 0.125,
        ramp_cm: float = 1.0,
    ) -> torch.Tensor:
        """Drive opacity -> 0 for any Gaussian lying outside this CuACD hull.

        Weight ramps smoothly from 0 at slack_cm to 1 at (slack_cm + ramp_cm),
        so far floaters (e.g. leaked table/background splats) are strongly
        suppressed to zero opacity instead of being dragged across the scene.
        """
        if xyz_w.shape[0] == 0:
            return xyz_w.new_zeros(())
        with torch.no_grad():
            g0_cm = self.signed_residual_m(xyz_w) * 100.0
            w = ((g0_cm - float(slack_cm)) / max(float(ramp_cm), 1e-4)).clamp(0.0, 1.0)
        if not bool((w > 0).any()):
            return xyz_w.new_zeros(())
        opa = opacity.reshape(-1)
        return (w * opa).sum() / max(float(xyz_w.shape[0]), 1.0)

    def banded_center_loss(
        self,
        xyz_w: torch.Tensor,
        opacity: torch.Tensor,
        slack_cm: float = 0.125,
        pull_band_cm: float = 2.0,
        beta_cm: float = 0.25,
    ) -> torch.Tensor:
        """Pull ONLY near-boundary splats (slack_cm < g_0 <= pull_band_cm) inward.

        Far floaters (g_0 > pull_band_cm) are intentionally NOT pulled into the object
        (they are background/table leaks handled by opacity_outside_loss + hard pruning).
        """
        if xyz_w.shape[0] == 0:
            return xyz_w.new_zeros(())
        g0_cm = self.signed_residual_m(xyz_w) * 100.0
        with torch.no_grad():
            in_band = (g0_cm > float(slack_cm)) & (g0_cm <= float(pull_band_cm))
        if not bool(in_band.any()):
            return xyz_w.new_zeros(())
        excess = F.relu(g0_cm[in_band] - float(slack_cm))
        pen = _huber_pos(excess, beta_cm)
        return (opacity.reshape(-1)[in_band].detach() * pen).sum() / max(float(xyz_w.shape[0]), 1.0)

    @torch.no_grad()
    def keep_mask(
        self,
        xyz_w: torch.Tensor,
        opacity: Optional[torch.Tensor] = None,
        keep_cm: float = 0.2,
        min_opacity: float = 0.05,
    ) -> torch.Tensor:
        """Boolean mask of Gaussians strictly inside this CuACD hull (+ keep_cm tolerance)."""
        g0_cm = self.signed_residual_m(xyz_w) * 100.0
        keep = g0_cm <= float(keep_cm)
        if opacity is not None and min_opacity > 0.0:
            keep = keep & (opacity.reshape(-1) >= float(min_opacity))
        return keep


class CuACDSceneOwnership:
    """Multi-hull exclusive 3D ownership across K CuACD object hulls (+ class 0 = background).

    Enforces the invariant:
      - Inside hull k* (unique deepest negative g_k <= margin_cm) -> strictly attribute/owner k*
      - Outside ALL hulls (min_k g_k > margin_cm) -> background (owner 0) or pruned from objects
    """

    def __init__(self, planes_by_obj: Dict[int, CuACDPlanes]):
        # obj_ids are 0-based object indices; semantic classes are 0=bg, 1..K=objects (or direct dict keys)
        self.obj_ids: List[int] = sorted(planes_by_obj.keys())
        self.planes: Dict[int, CuACDPlanes] = planes_by_obj

    @torch.no_grad()
    def assign_owner(
        self,
        xyz_w: torch.Tensor,
        margin_cm: float = 0.2,
        bg_id: int = -1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (owner_id [N], min_residual_cm [N]).

        Points inside one or more hulls get the hull with deepest (most negative) g_k.
        Points outside all hulls (min_k g_k > margin_cm) get bg_id.
        """
        n = xyz_w.shape[0]
        device = xyz_w.device
        owner = torch.full((n,), int(bg_id), dtype=torch.long, device=device)
        best_cm = torch.full((n,), 1e9, dtype=torch.float32, device=device)
        for oid in self.obj_ids:
            g_cm = self.planes[oid].signed_residual_m(xyz_w) * 100.0
            better = g_cm < best_cm
            best_cm = torch.where(better, g_cm, best_cm)
            owner = torch.where(better, torch.full_like(owner, int(oid)), owner)
        outside_all = best_cm > float(margin_cm)
        owner = torch.where(outside_all, torch.full_like(owner, int(bg_id)), owner)
        return owner, best_cm

    def ownership_ce_loss(
        self,
        xyz_w: torch.Tensor,
        logits: torch.Tensor,
        margin_cm: float = 0.2,
        ignore_band_cm: float = 0.3,
    ) -> torch.Tensor:
        """Cross-entropy loss enforcing 1-hull = 1-attribute purity on per-Gaussian logits [N, C].

        Convention: class 0 = background; class (oid + 1) = object oid.
        Points in the thin uncertain shell (margin_cm < min_g <= margin_cm + ignore_band_cm)
        are ignored so hard boundary discretization does not fight photometric gradients.
        """
        if xyz_w.shape[0] == 0:
            return logits.new_zeros(())
        owner, best_cm = self.assign_owner(xyz_w, margin_cm=margin_cm, bg_id=-1)
        targets = torch.where(owner >= 0, owner + 1, torch.zeros_like(owner))
        in_uncertain = (best_cm > float(margin_cm)) & (best_cm <= float(margin_cm + ignore_band_cm))
        valid = (~in_uncertain) & (targets < logits.shape[1])
        if not bool(valid.any()):
            return logits.new_zeros(())
        return F.cross_entropy(logits[valid], targets[valid])


def load_scene_cuacd_planes(mesh_dir: str | Path, obj_names: List[str], device: str = "cuda") -> Dict[int, CuACDPlanes]:
    """Load CuACDPlanes per object index k from <mesh_dir>/<obj_name>/convex_planes_*.npz."""
    root = Path(mesh_dir)
    out: Dict[int, CuACDPlanes] = {}
    for k, name in enumerate(obj_names):
        od = root / name
        if not od.exists():
            continue
        npzs = sorted(od.glob("convex_planes_*.npz"))
        if npzs:
            out[k] = CuACDPlanes(npzs, device=device)
    return out
