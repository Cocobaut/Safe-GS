"""Bayesian Multi-View VLM Physical Property Estimation for Stage 16.1 (prepare_assets.py).

Combines:
  - NeRF2Physics (CVPR 2024, arXiv:2404.04330): mass = volumetric integration of VLM density
  - GaussianProperty (arXiv:2412.11258): training-free multi-view VLM material reasoning on 2D views
  - PhysGS (CVPR 2026, arXiv:2511.18570): per-view VLM priors fused via Bayesian precision-weighted
    posterior aggregation with aleatoric + epistemic uncertainty estimation.

Pipeline (0 GB VRAM, pure `requests`, zero extra SDK dependencies):
  1. Computes exact metric volume V (m^3) and bounding box (W, D, H) from the watertight
     Stage-5 object mesh (mesh_object_placed.ply scaled by sim_scale).
  2. Auto-discovers K=3 clean 360-degree isolated RGB views of the object.
  3. Queries a VLM independently on each view k = 1..K for (mean, std, confidence) of
     material density, fill_ratio, friction, and discrete mode (rigid | articulated | flex).
  4. Fuses all K views via Bayesian precision-weighted posterior + error propagation to produce:
       - MAP discrete mode + posterior probability
       - Posterior mass +/- total uncertainty (aleatoric + epistemic)
       - Posterior friction +/- uncertainty
     and writes full per-view + posterior provenance to <run>/step16_physics_engine/vlm_physics.json.

Environment variables (checked in order):
  - GEMINI_API_KEY / GOOGLE_API_KEY  -> Gemini REST API (default: gemini-2.5-flash)
  - OPENAI_API_KEY                   -> OpenAI REST API (default: gpt-4o-mini)
  - OPENROUTER_API_KEY               -> OpenRouter REST API (default: google/gemini-2.5-flash)
  - VLM_BASE_URL + VLM_API_KEY       -> Any OpenAI-compatible endpoint (incl. local Ollama)

Standalone test:
  python src/tools_physics/vlm_physics.py --run D:/outputs/outputs/outputs/LERF/ours/teatime_cafe_box --dry-run
"""
from __future__ import annotations

import base64
import json
import os
import re
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


PROMPT_TEMPLATE = """You are a robotics and physics simulation expert configuring MuJoCo.
Look at this single view of an isolated 3D tabletop object. Its reconstructed watertight 3D mesh has:
- Bounding box size (W x D x H): {w_cm:.1f} x {d_cm:.1f} x {h_cm:.1f} cm
- Watertight mesh volume: {vol_cm3:.1f} cm^3

Estimate realistic physical parameters AND their uncertainty (1-sigma standard deviation) for MuJoCo simulation.
Return ONLY a valid JSON object (no markdown fences, no extra text) with these exact keys:
{{
  "object_name": "<short object name>",
  "material": "<primary material, e.g. folded paper napkin, kraft coffee bag with beans, ceramic mug>",
  "mode": "<one of: rigid, articulated, flex>",
  "confidence": <float in 0.1..1.0, how clear/unambiguous this view is>,
  "density_kg_m3": <float, realistic bulk density of the material in kg/m^3>,
  "density_std": <float, 1-sigma uncertainty of density in kg/m^3>,
  "fill_ratio": <float in 0.05..1.0, effective solid/filled fraction inside the mesh volume>,
  "fill_std": <float in 0.02..0.4, 1-sigma uncertainty of fill_ratio (higher if interior could be hollow/full)>,
  "friction": <float in 0.3..1.8, sliding friction coefficient against wood>,
  "friction_std": <float in 0.05..0.5, 1-sigma uncertainty of friction>,
  "youngs_modulus_pa": <float, only relevant if mode is flex; e.g. 600.0 for cloth/napkin>,
  "reasoning": "<one short sentence explaining mode, mass, and uncertainty>"
}}

Guidelines:
- Use "articulated" for thin foldable sheet-like objects (napkin, cloth, towel, paper sheet).
- Use "flex" for soft squishy deformable objects (sponge, plush).
- Use "rigid" for solid or semi-rigid objects (coffee bag, box, mug, apple, bottle, plate, organizer).
- Keep mass = density_kg_m3 * fill_ratio * volume_m3 realistic for everyday tabletop objects."""


def mesh_volume_m3(verts: np.ndarray, faces: np.ndarray) -> float:
    """Exact signed volume (m^3) of a closed triangle mesh using divergence theorem."""
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if len(F) == 0:
        return 0.0
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.abs(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum()) / 6.0)


def find_object_views(run_dir: Path, max_views: int = 3) -> list[Path]:
    """Find up to `max_views` evenly-spaced clean RGB views of the isolated object from Stage 5."""
    run = Path(run_dir)
    candidates: list[Path] = []
    search_patterns = [
        "step14_instantmesh/3_view_selection/*.png",
        "step13_instantmesh/3_view_selection/*.png",
        "step14_instantmesh/3_view_selection/**/*.png",
        "step13_instantmesh/3_view_selection/**/*.png",
        "step14_instantmesh/2_orbit_video/*.png",
        "step13_instantmesh/2_orbit_video/*.png",
        "step14_instantmesh/2_orbit_video/**/*.png",
        "step13_instantmesh/2_orbit_video/**/*.png",
    ]
    for pat in search_patterns:
        hits = [
            p for p in sorted(run.glob(pat))
            if p.is_file() and not any(bad in p.name.lower() for bad in ("mask", "depth", "alpha", "grid", "plot"))
        ]
        if hits:
            candidates = hits
            break
    if not candidates:
        return []
    if len(candidates) <= max_views:
        return candidates
    idxs = np.linspace(0, len(candidates) - 1, max_views, dtype=int)
    return [candidates[i] for i in idxs]


def bayesian_fuse_scalar(means: list[float], stds: list[float], confs: list[float], min_std: float = 1e-3) -> dict:
    """Precision-weighted Gaussian Bayesian fusion across K views (aleatoric + epistemic std)."""
    mu = np.asarray(means, dtype=np.float64)
    sd = np.maximum(np.asarray(stds, dtype=np.float64), min_std)
    cf = np.clip(np.asarray(confs, dtype=np.float64), 0.1, 1.0)
    # Effective per-view variance increases when view confidence is low
    var_eff = (sd ** 2) / cf
    prec = 1.0 / var_eff
    prec_sum = float(prec.sum())
    mu_post = float((prec * mu).sum() / prec_sum)
    std_aleatoric = float(np.sqrt(1.0 / prec_sum))
    var_epistemic = float((prec * (mu - mu_post) ** 2).sum() / prec_sum) if len(mu) > 1 else 0.0
    std_epistemic = float(np.sqrt(max(var_epistemic, 0.0)))
    std_total = float(np.sqrt(std_aleatoric ** 2 + std_epistemic ** 2))
    return {
        "mean": mu_post,
        "std_aleatoric": std_aleatoric,
        "std_epistemic": std_epistemic,
        "std_total": std_total,
    }


def fuse_multiview_predictions(view_preds: list[dict], vol_m3: float) -> dict:
    """Fuse per-view VLM predictions via Bayesian posterior aggregation + mass error propagation."""
    confs = [float(np.clip(float(p.get("confidence", 0.7)), 0.1, 1.0)) for p in view_preds]

    # 1. Confidence-weighted Bayesian vote for discrete simulation mode
    mode_scores: dict[str, float] = {"rigid": 0.0, "articulated": 0.0, "flex": 0.0}
    for p, c in zip(view_preds, confs):
        m = str(p.get("mode", "rigid")).strip().lower()
        if m not in mode_scores:
            m = "rigid"
        mode_scores[m] += c
    total_c = max(sum(mode_scores.values()), 1e-9)
    mode_probs = {k: round(v / total_c, 3) for k, v in mode_scores.items()}
    best_mode = max(mode_scores, key=mode_scores.get)

    # 2. Bayesian precision-weighted fusion for continuous properties
    dens_list = [float(np.clip(float(p.get("density_kg_m3", 300.0)), 15.0, 8000.0)) for p in view_preds]
    dens_stds = [float(np.clip(float(p.get("density_std", 0.25 * d)), 5.0, 2000.0)) for p, d in zip(view_preds, dens_list)]
    fill_list = [float(np.clip(float(p.get("fill_ratio", 0.5)), 0.05, 1.0)) for p in view_preds]
    fill_stds = [float(np.clip(float(p.get("fill_std", 0.15)), 0.02, 0.5)) for p in view_preds]
    fric_list = [float(np.clip(float(p.get("friction", 1.0)), 0.3, 1.8)) for p in view_preds]
    fric_stds = [float(np.clip(float(p.get("friction_std", 0.2)), 0.05, 0.6)) for p in view_preds]
    young_list = [float(np.clip(float(p.get("youngs_modulus_pa", 600.0)), 100.0, 1e6)) for p in view_preds]

    f_dens = bayesian_fuse_scalar(dens_list, dens_stds, confs, min_std=5.0)
    f_fill = bayesian_fuse_scalar(fill_list, fill_stds, confs, min_std=0.02)
    f_fric = bayesian_fuse_scalar(fric_list, fric_stds, confs, min_std=0.05)

    # 3. Mass = rho * fill_ratio * V + first-order uncertainty propagation
    rho_mu, rho_sd = f_dens["mean"], f_dens["std_total"]
    fill_mu, fill_sd = float(np.clip(f_fill["mean"], 0.05, 1.0)), f_fill["std_total"]
    raw_mass = rho_mu * fill_mu * vol_m3
    rel_unc = float(np.sqrt((rho_sd / max(rho_mu, 1e-6)) ** 2 + (fill_sd / max(fill_mu, 1e-6)) ** 2))
    mass = float(np.clip(raw_mass, 0.015, 5.0))
    mass_std = float(mass * rel_unc)
    young = float(np.average(young_list, weights=confs))

    best_idx = int(np.argmax(confs))
    return {
        "object_name": str(view_preds[best_idx].get("object_name", "unknown")),
        "material": str(view_preds[best_idx].get("material", "unknown")),
        "mode": best_mode,
        "mode_probs": mode_probs,
        "density_kg_m3": round(rho_mu, 1),
        "density_std": round(rho_sd, 1),
        "fill_ratio": round(fill_mu, 3),
        "fill_std": round(fill_sd, 3),
        "raw_mass_kg": round(raw_mass, 4),
        "object_mass": round(mass, 4),
        "object_mass_std": round(mass_std, 4),
        "friction": round(float(np.clip(f_fric["mean"], 0.3, 1.8)), 3),
        "friction_std": round(f_fric["std_total"], 3),
        "flex_young": round(young, 1),
        "bayesian_details": {
            "density": {k: round(v, 2) for k, v in f_dens.items()},
            "fill_ratio": {k: round(v, 4) for k, v in f_fill.items()},
            "friction": {k: round(v, 4) for k, v in f_fric.items()},
        },
        "reasoning": str(view_preds[best_idx].get("reasoning", "")),
    }


def _encode_image_b64(img_path: Path, max_side: int = 512) -> tuple[str, str]:
    import cv2

    im = cv2.imread(str(img_path))
    if im is None:
        return base64.b64encode(img_path.read_bytes()).decode("ascii"), "image/png"
    h, w = im.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        im = cv2.resize(im, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", im)
    raw = buf.tobytes() if ok else img_path.read_bytes()
    return base64.b64encode(raw).decode("ascii"), "image/png"


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text.strip(), flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in VLM reply: {text[:200]}")
    return json.loads(m.group(0))


def _call_gemini(prompt: str, img_path: Path, api_key: str, model: str) -> str:
    import requests

    b64, mime = _encode_image_b64(img_path)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": mime, "data": b64}}]}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    resp = requests.post(url, json=payload, timeout=45)
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"]


def _call_openai_compat(prompt: str, img_path: Path, api_key: str, model: str, base_url: str) -> str:
    import requests

    b64, mime = _encode_image_b64(img_path)
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }],
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def detect_provider(model_override: str | None = None) -> tuple[str, str, str, str] | None:
    env_model = model_override or os.environ.get("VLM_MODEL")
    if os.environ.get("VLM_BASE_URL"):
        return (
            "openai_compat",
            os.environ.get("VLM_API_KEY", ""),
            env_model or "qwen2.5vl:3b",
            os.environ["VLM_BASE_URL"],
        )
    gem = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if gem:
        return ("gemini", gem, env_model or "gemini-2.5-flash", "")
    oai = os.environ.get("OPENAI_API_KEY")
    if oai:
        return ("openai_compat", oai, env_model or "gpt-4o-mini", "https://api.openai.com/v1")
    or_key = os.environ.get("OPENROUTER_API_KEY")
    if or_key:
        return ("openai_compat", or_key, env_model or "google/gemini-2.5-flash", "https://openrouter.ai/api/v1")
    return None


def estimate_physical_properties(
    run_dir: Path,
    obj_verts_sim: np.ndarray,
    obj_faces: np.ndarray,
    out_dir: Path | None = None,
    model: str | None = None,
    max_views: int = 3,
    dry_run: bool = False,
) -> dict | None:
    """Per-view VLM querying + PhysGS-style Bayesian posterior fusion."""
    V = np.asarray(obj_verts_sim, dtype=np.float64)
    lo, hi = V.min(0), V.max(0)
    w_cm, d_cm, h_cm = ((hi - lo) * 100.0).tolist()
    vol_m3 = mesh_volume_m3(V, obj_faces)
    vol_cm3 = vol_m3 * 1e6
    views = find_object_views(run_dir, max_views=max_views)

    prompt = PROMPT_TEMPLATE.format(w_cm=w_cm, d_cm=d_cm, h_cm=h_cm, vol_cm3=vol_cm3)
    prov = detect_provider(model)

    if dry_run:
        info = {
            "dry_run": True,
            "method": "Bayesian Multi-View VLM Fusion (PhysGS / GaussianProperty / NeRF2Physics)",
            "run_dir": str(run_dir),
            "bbox_cm": [round(w_cm, 2), round(d_cm, 2), round(h_cm, 2)],
            "volume_cm3": round(vol_cm3, 2),
            "views": [str(p) for p in views],
            "provider": prov[0] if prov else None,
            "model": prov[2] if prov else None,
        }
        print(json.dumps(info, indent=2))
        return None

    if prov is None:
        print("[16.1] VLM physics skipped: set GEMINI_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY, or VLM_BASE_URL")
        return None
    if not views:
        print("[16.1] VLM physics skipped: no isolated object RGB views found under step13/14_instantmesh")
        return None

    provider, api_key, mdl, base_url = prov
    view_preds: list[dict] = []
    for vp in views:
        try:
            raw_text = (
                _call_gemini(prompt, vp, api_key, mdl)
                if provider == "gemini"
                else _call_openai_compat(prompt, vp, api_key, mdl, base_url)
            )
            pred = _extract_json(raw_text)
            pred["_view"] = str(vp)
            view_preds.append(pred)
        except Exception as e:
            print(f"[16.1] VLM view {vp.name} failed ({type(e).__name__}: {e})")

    if not view_preds:
        print("[16.1] VLM physics failed on all views -> falling back to YAML/defaults")
        return None

    fused = fuse_multiview_predictions(view_preds, vol_m3)
    result = {
        "method": "bayesian_multiview_vlm",
        "provider": provider,
        "model": mdl,
        "n_views": len(view_preds),
        "views": [p["_view"] for p in view_preds],
        "bbox_cm": [round(w_cm, 2), round(d_cm, 2), round(h_cm, 2)],
        "volume_cm3": round(vol_cm3, 2),
        **fused,
        "per_view_predictions": view_preds,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "vlm_physics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[16.1] Bayesian VLM ({mdl}, {len(view_preds)} views): {result['object_name']} [{result['material']}] -> "
        f"mode={result['mode']} (p={result['mode_probs'][result['mode']]:.2f}), "
        f"mass={result['object_mass']:.3f} +/- {result['object_mass_std']:.3f} kg, "
        f"friction={result['friction']:.2f} +/- {result['friction_std']:.2f}"
    )
    return result


def main():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import physics_io as pio
    import mesh_io as mio

    ap = ArgumentParser(description="Bayesian multi-view VLM physical property estimation for Safe-GS.")
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", default="LERF")
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-views", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run = pio.resolve_run_dir(args.run, args.dataset)
    cfg = pio.load_physics_cfg(run)
    inp = pio.find_inputs(run, cfg.get("target_id"))
    OV, OF, _ = mio.read_mesh(inp["object_mesh"])
    s = float(cfg["sim_scale"])
    estimate_physical_properties(
        run, OV * s, OF, out_dir=pio.out_dir(run), model=args.model, max_views=args.max_views, dry_run=args.dry_run
    )


if __name__ == "__main__":
    main()
