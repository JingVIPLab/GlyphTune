# -*- coding: utf-8 -*-
"""
Decoupled global SDS add-on for SVGDreamer.

Design rules (the whole point of this file):

1. Opt-in only. ``GlobalSDSModule.from_cfg`` returns ``None`` unless
   ``x.global_sds.use=True``, so with the switch off the training loop adds a
   no term; the caller skips even importing this file when disabled.
2. No edits to ``VPSD_pipeline.py``. Everything here is built on attributes the
   stock ``VectorizedParticleSDSPipeline`` already exposes (``unet``,
   ``scheduler``, ``tokenizer``, ``text_encoder``, ``encode2latent``,
   ``alphas``, ``schedule_timestep``).
3. Never disables another loss. This module only ever returns an extra scalar;
   the point/medians/skeleton/overflow terms are not visible from here and must
   stay on regardless of the switch.

The module provides two independent terms:

* ``scene``  – SDS on the whole canvas with a scene prompt. This is the "global
  SDS" proper: it can carry a different prompt from the VPSD/VSD objective.
* ``local``  – per-region SDS. Each region renders only the paths currently
  assigned to it, cropped to its mask bbox and letterboxed, so the UNet sees an
  object filling the frame instead of a blob inside a whole character.

Either term can run alone.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import pydiffvg
except ImportError:  # keeps the file importable for config-only unit tests
    pydiffvg = None

INK_PROMPT_SUFFIX = "black ink drawing, simple silhouette, no color, no background"

_REQUIRED_GUIDANCE_ATTRS = (
    "unet", "scheduler", "tokenizer", "text_encoder",
    "encode2latent", "alphas", "schedule_timestep", "device",
)


def ink_prompt(prompt: str, enabled: bool) -> str:
    """Pin the domain to ink so SDS does not chase a photograph."""
    p = (prompt or "").strip()
    if not enabled or not p:
        return p
    low = p.lower()
    if "ink" in low or "silhouette" in low:
        return p
    return f"{p}, {INK_PROMPT_SUFFIX}"


def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        try:
            return cfg.get(key, default)
        except TypeError:
            pass
    return getattr(cfg, key, default)


def letterbox_to_square(img: torch.Tensor, out_size: int, pad_value: float) -> torch.Tensor:
    """Pad a (1,C,H,W) tensor to a square with pad_value, then resize to out_size."""
    _, _, h, w = img.shape
    side = max(int(h), int(w), 1)
    pad_y1, pad_x1 = (side - h) // 2, (side - w) // 2
    sq = F.pad(img, (pad_x1, side - w - pad_x1, pad_y1, side - h - pad_y1), value=pad_value)
    if side != out_size:
        sq = F.interpolate(sq, size=(out_size, out_size), mode="bilinear", align_corners=False)
    return sq


class RegionSpec:
    """Static per-region data derived from a mask file, in canvas resolution."""

    def __init__(self, name: str, prompt: str, mask_path: str, canvas_w: int, canvas_h: int,
                 context_ratio: float = 0.25, min_crop: int = 128, mask_dilation_px: int = 10,
                 latent_res: int = 64, use_ink_suffix: bool = True):
        if not mask_path or not os.path.exists(mask_path):
            raise FileNotFoundError(
                f"[GlobalSDS] region '{name}' ({prompt!r}): mask not found: {mask_path!r}. "
                f"Refusing to start rather than silently dropping the local term.")
        from PIL import Image
        img = Image.open(mask_path).convert("L").resize((canvas_w, canvas_h), Image.LANCZOS)
        mask = (np.array(img) < 128)
        if mask.sum() == 0:
            raise ValueError(f"[GlobalSDS] region '{name}' mask {mask_path!r} is empty after thresholding")

        self.name = name
        self.prompt = ink_prompt(prompt, use_ink_suffix)
        self.mask_path = mask_path
        self.canvas_w, self.canvas_h = canvas_w, canvas_h
        self.mask = mask
        self.area_px = int(mask.sum())

        ys, xs = np.where(mask)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        self.tight_bbox = (x0, y0, x1, y1)
        self.crop_box = self._padded_box(x0, y0, x1, y1, context_ratio, min_crop)
        cx0, cy0, cx1, cy1 = self.crop_box
        self.crop_w, self.crop_h = cx1 - cx0, cy1 - cy0
        self.area_frac = float(self.crop_w * self.crop_h) / float(canvas_w * canvas_h)

        m = torch.from_numpy(mask.astype(np.float32))[None, None]
        if mask_dilation_px > 0:
            k = 2 * int(mask_dilation_px) + 1
            m = F.max_pool2d(m, kernel_size=k, stride=1, padding=k // 2)
        m_sq = letterbox_to_square(m[:, :, cy0:cy1, cx0:cx1], out_size=latent_res, pad_value=0.0)
        self.mask_latent = m_sq.clamp(0, 1).expand(-1, 4, -1, -1).contiguous()
        self.mask_fill_in_crop = float(m_sq.mean().item())

    def _padded_box(self, x0, y0, x1, y1, ratio, min_crop):
        w, h = x1 - x0, y1 - y0
        px, py = max(int(round(w * ratio)), 0), max(int(round(h * ratio)), 0)
        nx0, ny0 = max(0, x0 - px), max(0, y0 - py)
        nx1, ny1 = min(self.canvas_w, x1 + px), min(self.canvas_h, y1 + py)
        if nx1 - nx0 < min_crop:
            want = min(min_crop, self.canvas_w)
            nx0 = max(0, min(nx0 - (want - (nx1 - nx0)) // 2, self.canvas_w - want))
            nx1 = nx0 + want
        if ny1 - ny0 < min_crop:
            want = min(min_crop, self.canvas_h)
            ny0 = max(0, min(ny0 - (want - (ny1 - ny0)) // 2, self.canvas_h - want))
            ny1 = ny0 + want
        return (int(nx0), int(ny0), int(nx1), int(ny1))

    def describe(self) -> str:
        return (f"'{self.name}' prompt={self.prompt!r} area={self.area_px}px "
                f"bbox={self.tight_bbox} crop={self.crop_box} "
                f"({self.crop_w}x{self.crop_h}, area_frac={self.area_frac:.3f}, "
                f"fill={self.mask_fill_in_crop:.2f})")


def _shape_points(shape) -> Optional[np.ndarray]:
    if isinstance(shape, (pydiffvg.Path, pydiffvg.Polygon)):
        return shape.points.data.detach().cpu().numpy()
    if isinstance(shape, (pydiffvg.Circle, pydiffvg.Ellipse)):
        return np.array([[shape.center[0].item(), shape.center[1].item()]], dtype=np.float32)
    if isinstance(shape, pydiffvg.Rect):
        return np.array([[(shape.p_min[0].item() + shape.p_max[0].item()) / 2,
                          (shape.p_min[1].item() + shape.p_max[1].item()) / 2]], dtype=np.float32)
    return None


def assign_shape_groups(shapes, shape_groups, specs: Sequence[RegionSpec],
                        canvas_w: int, canvas_h: int) -> List[int]:
    """Exclusive region index per shape_group (-1 = unassigned). Ties go to the earlier region."""
    out = []
    for sg in shape_groups:
        pts = _shape_points(shapes[sg.shape_ids[0]])
        if pts is None or len(pts) == 0:
            out.append(-1)
            continue
        best, best_cov = -1, 0
        for ri, spec in enumerate(specs):
            h_m, w_m = spec.mask.shape
            sx = (pts[:, 0] * w_m / canvas_w).round().astype(int).clip(0, w_m - 1)
            sy = (pts[:, 1] * h_m / canvas_h).round().astype(int).clip(0, h_m - 1)
            cov = int(spec.mask[sy, sx].sum())
            if cov > best_cov:
                best, best_cov = ri, cov
        out.append(best)
    return out


def _sds_view_shape(shape, width_boost: float):
    """Share control points, thicken the stroke only in the SDS raster."""
    if width_boost == 1.0 or not isinstance(shape, pydiffvg.Path):
        return shape
    closed = getattr(shape, "is_closed", True)
    if torch.is_tensor(closed):
        closed = bool(closed.item())
    return pydiffvg.Path(
        num_control_points=shape.num_control_points,
        points=shape.points,
        stroke_width=shape.stroke_width.detach() * float(width_boost),
        is_closed=closed,
    )


def render_subset(renderer, idxs: Sequence[int], seed: int = 0, width_boost: float = 1.0) -> torch.Tensor:
    """Render only the given shape_groups; gradients still reach the shared parameters."""
    sub_shapes, sub_groups = [], []
    for local_i, gi in enumerate(idxs):
        sg = renderer.shape_groups[gi]
        sub_shapes.append(_sds_view_shape(renderer.shapes[sg.shape_ids[0]], width_boost))
        sub_groups.append(pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([local_i]),
            fill_color=sg.fill_color,
            stroke_color=sg.stroke_color,
            use_even_odd_rule=getattr(sg, "use_even_odd_rule", True),
        ))
    return renderer.render_image(renderer.canvas_width, renderer.canvas_height,
                                 sub_shapes, sub_groups, seed=seed)


class GlobalSDSModule:
    """Extra SDS terms that plug into the VPSD loop without touching any other loss."""

    CONFIG_KEY = "global_sds"

    def __init__(self, guidance, renderers, cfg, device, style: str = "ink",
                 log_dir=None, printer=print):
        missing = [a for a in _REQUIRED_GUIDANCE_ATTRS if not hasattr(guidance, a)]
        if missing:
            raise AttributeError(
                f"[GlobalSDS] guidance pipeline is missing {missing}. This add-on only uses stock "
                f"VectorizedParticleSDSPipeline attributes; check you passed the VPSD pipeline.")

        self.guidance = guidance
        self.device = device
        self.style = style
        self.printer = printer
        self.log_dir = log_dir
        self._text_cache: Dict[Tuple[str, str], torch.Tensor] = {}
        self._seed = torch.initial_seed()

        self.weight = float(_cfg_get(cfg, "weight", 1.0))
        self.warmup = int(_cfg_get(cfg, "warmup", 0))
        self.share_t = bool(_cfg_get(cfg, "share_t", True))
        self.use_ink_suffix = bool(_cfg_get(cfg, "ink_prompt_suffix", style == "ink"))
        self.log_every = int(_cfg_get(cfg, "log_every", 100))

        scene_cfg = _cfg_get(cfg, "scene", None)
        self.scene_use = bool(_cfg_get(scene_cfg, "use", True))
        self.scene_weight = float(_cfg_get(scene_cfg, "weight", 1.0))
        self.scene_prompt_override = _cfg_get(scene_cfg, "prompt", None)

        local_cfg = _cfg_get(cfg, "local", None)
        self.local_use = bool(_cfg_get(local_cfg, "use", False))
        self.local_weight = float(_cfg_get(local_cfg, "weight", 1.0))
        self.local_grad_norm = str(_cfg_get(local_cfg, "grad_norm", "none"))
        self.local_context = str(_cfg_get(local_cfg, "context", "none"))
        self.local_width_boost = float(_cfg_get(local_cfg, "ink_width_boost",
                                                4.0 if style == "ink" else 1.0))
        self.specs: List[RegionSpec] = []
        if self.local_use:
            regions = list(_cfg_get(local_cfg, "regions", []) or [])
            if not regions:
                raise ValueError("[GlobalSDS] local.use=True but local.regions is empty")
            cw, ch = renderers[0].canvas_width, renderers[0].canvas_height
            for i, r in enumerate(regions):
                prompt = str(_cfg_get(r, "prompt", "")).strip()
                if not prompt:
                    raise ValueError(f"[GlobalSDS] local region {i} has an empty prompt")
                self.specs.append(RegionSpec(
                    name=str(_cfg_get(r, "name", f"region{i}")),
                    prompt=prompt,
                    mask_path=str(_cfg_get(r, "mask_path", "")),
                    canvas_w=cw, canvas_h=ch,
                    context_ratio=float(_cfg_get(local_cfg, "context_ratio", 0.25)),
                    min_crop=int(_cfg_get(local_cfg, "min_crop", 128)),
                    mask_dilation_px=int(_cfg_get(local_cfg, "mask_dilation_px", 10)),
                    use_ink_suffix=self.use_ink_suffix,
                ))

        if not self.scene_use and not self.local_use:
            raise ValueError("[GlobalSDS] use=True but both scene.use and local.use are False")

    @classmethod
    def from_cfg(cls, x_cfg, renderers, guidance, device, style: str = "ink",
                 log_dir=None, printer=print) -> Optional["GlobalSDSModule"]:
        """Return a module only when the switch is on; otherwise None (pipeline stays stock)."""
        cfg = _cfg_get(x_cfg, cls.CONFIG_KEY, None)
        if cfg is None or not bool(_cfg_get(cfg, "use", False)):
            return None
        mod = cls(guidance, renderers, cfg, device, style=style, log_dir=log_dir, printer=printer)
        mod._log_banner()
        return mod

    def _log_banner(self):
        self.printer(
            f"[GlobalSDS] enabled | weight={self.weight} warmup={self.warmup} "
            f"scene={'on' if self.scene_use else 'off'}(w={self.scene_weight}) "
            f"local={'on' if self.local_use else 'off'}(w={self.local_weight}, "
            f"{len(self.specs)} regions)")
        self.printer("[GlobalSDS] decoupled add-on: no other loss is modified or disabled by this module")
        for s in self.specs:
            self.printer(f"[GlobalSDS]   {s.describe()}")

    def _text_embeddings(self, prompt: str, negative_prompt: Optional[str]) -> torch.Tensor:
        key = (prompt, negative_prompt or "")
        if key in self._text_cache:
            return self._text_cache[key]
        g = self.guidance
        with torch.no_grad():
            def _enc(txt):
                ids = g.tokenizer(txt, padding="max_length",
                                  max_length=g.tokenizer.model_max_length,
                                  truncation=True, return_tensors="pt").input_ids.to(self.device)
                return g.text_encoder(ids)[0]
            emb = torch.cat([_enc(negative_prompt or ""), _enc(prompt)])
        self._text_cache[key] = emb
        return emb

    @contextmanager
    def _plain_attention(self):
        """Use frozen base attention for SDS, restoring region control afterwards.

        Region controllers belong to the original prompt/loop and can carry
        mutable counters. They must not run on this independent scene prompt.
        """
        g = self.guidance
        original = getattr(g, "original_attn_processors", None)
        if getattr(g, "region_attention_controller", None) is None or not original:
            yield
            return
        active = dict(g.unet.attn_processors)
        try:
            g.unet.set_attn_processor(dict(original))
            yield
        finally:
            g.unet.set_attn_processor(active)

    def _sds(self, images: torch.Tensor, prompt: str, t: torch.Tensor,
             negative_prompt: Optional[str], grad_scale: float,
             mask_latent: Optional[torch.Tensor] = None,
             scale: float = 1.0) -> Tuple[torch.Tensor, float]:
        """Plain SDS on a differentiable image batch. Returns (loss, grad_norm)."""
        g = self.guidance
        latents = g.encode2latent(images).to(self.device)
        with torch.no_grad():
            noise = torch.randn_like(latents)
            latents_noisy = g.scheduler.add_noise(latents, noise, t)
            emb = self._text_embeddings(prompt, negative_prompt)
            n = latents_noisy.shape[0]
            emb_b = torch.cat([emb[:1].expand(n, -1, -1), emb[1:].expand(n, -1, -1)])
            with self._plain_attention():
                noise_pred = g.unet(
                    torch.cat([latents_noisy] * 2), t,
                    encoder_hidden_states=emb_b,
                    cross_attention_kwargs={'scale': 0.0} if getattr(g, "phi_single", False) else {},
                ).sample
            prediction_type = _cfg_get(getattr(g.scheduler, "config", None),
                                       "prediction_type", "epsilon")
            alpha = g.alphas[t].float().reshape(-1, 1, 1, 1)
            if prediction_type == "v_prediction":
                noisy_batch = torch.cat([latents_noisy] * 2).float()
                noise_pred = alpha.sqrt() * noise_pred.float() + (1 - alpha).sqrt() * noisy_batch
            elif prediction_type != "epsilon":
                raise ValueError(f"[GlobalSDS] unsupported prediction_type: {prediction_type}")
            noise_uncond, noise_cond = noise_pred.float().chunk(2)
            guidance_scale = float(getattr(g, "guidance_scale", 7.5))
            noise_cfg = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            residual = noise_cfg - noise.float()
            if mask_latent is not None:
                residual = residual * mask_latent.to(self.device, dtype=latents.dtype)
            w = 1 - alpha
            grad = torch.nan_to_num(grad_scale * float(scale) * w * residual)
            clip_val = getattr(g, "grad_clip_val", None)
            if clip_val is not None and clip_val > 0:
                grad = grad.clamp(-clip_val, clip_val)
        # Keep the surrogate in fp32: fp16 sums can overflow or erase a small
        # gradient when subtracting it from a large latent. VAE stays differentiable.
        latents_fp32 = latents.float()
        target = (latents_fp32 - grad).detach()
        return (0.5 * F.mse_loss(latents_fp32, target, reduction="sum") / latents.shape[0],
                float(grad.norm().item()))

    def _scene_loss(self, renderers, raster_imgs, text_prompt, t, negative_prompt,
                    grad_scale, out_size, dtype) -> Tuple[torch.Tensor, str]:
        if raster_imgs is None:
            raster_imgs = torch.cat([r.get_image() for r in renderers], dim=0)
        imgs = raster_imgs
        if imgs.shape[-1] != out_size or imgs.shape[-2] != out_size:
            imgs = F.interpolate(imgs, size=(out_size, out_size), mode="bilinear", align_corners=False)
        prompt = ink_prompt(self.scene_prompt_override or text_prompt, self.use_ink_suffix)
        loss, gn = self._sds(imgs.to(dtype), prompt, t, negative_prompt, grad_scale)
        return loss * self.scene_weight, f"G:{gn:.1e}"

    def _local_loss(self, renderers, t, negative_prompt, grad_scale, out_size, dtype,
                    step: int) -> Tuple[torch.Tensor, str]:
        total = torch.zeros((), device=self.device)
        norms: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        for renderer in renderers:
            assignments = assign_shape_groups(renderer.shapes, renderer.shape_groups, self.specs,
                                              renderer.canvas_width, renderer.canvas_height)
            by_region: Dict[int, List[int]] = {ri: [] for ri in range(len(self.specs))}
            for gi, ri in enumerate(assignments):
                if ri >= 0:
                    by_region[ri].append(gi)
            for ri, spec in enumerate(self.specs):
                idxs = by_region[ri]
                counts[spec.name] = len(idxs)
                if not idxs:
                    continue
                img = render_subset(renderer, idxs, seed=step, width_boost=self.local_width_boost)
                if self.local_context == "detached":
                    others = [gi for rj, lst in by_region.items() if rj != ri for gi in lst]
                    if others:
                        with torch.no_grad():
                            ctx = render_subset(renderer, others, seed=step,
                                                width_boost=self.local_width_boost)
                        img = img * ctx
                x0, y0, x1, y1 = spec.crop_box
                crop = letterbox_to_square(img[:, :, y0:y1, x0:x1], out_size, pad_value=1.0)
                if self.local_grad_norm == "area":
                    scale = spec.area_frac
                elif self.local_grad_norm == "sqrt":
                    scale = spec.area_frac ** 0.5
                else:
                    scale = 1.0
                loss, gn = self._sds(crop.to(dtype), spec.prompt, t, negative_prompt,
                                     grad_scale, mask_latent=spec.mask_latent, scale=scale)
                total = total + loss
                norms[spec.name] = gn
        total = total / max(len(renderers), 1) * self.local_weight
        info = "L[" + ",".join(f"{k}:{counts.get(k, 0)}p/{norms.get(k, 0):.1e}" for k in counts) + "]"
        return total, info

    def step_loss(self, renderers, step: int, text_prompt: str,
                  negative_prompt: Optional[str] = None, grad_scale: float = 1.0,
                  out_size: int = 512, t_override=None,
                  raster_imgs: Optional[torch.Tensor] = None,
                  dtype: Optional[torch.dtype] = None) -> Tuple[Optional[torch.Tensor], str]:
        """Additive scalar with RNG isolated from the existing VPSD/phi updates.

        Returns ``None`` while inactive so the caller adds nothing at all. Adding
        a zero tensor would be numerically neutral but still append a node to the
        autograd graph, which reorders diffvg's atomic gradient accumulation and
        makes an inactive run drift from a stock run for no reason.
        """
        if step < self.warmup or self.weight == 0:
            return None, ""
        device = torch.device(self.device)
        devices = [] if device.type != "cuda" else [
            device.index if device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=devices):
            seed = (self._seed + 1000003 + int(step)) % (2**63 - 1)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            return self._step_loss(renderers, step, text_prompt, negative_prompt,
                                   grad_scale, out_size, t_override, raster_imgs, dtype)

    def _step_loss(self, renderers, step, text_prompt, negative_prompt,
                   grad_scale, out_size, t_override, raster_imgs, dtype):
        zero = torch.tensor(0., device=self.device)
        dtype = dtype or (raster_imgs.dtype if raster_imgs is not None else torch.float32)
        t = self.guidance.schedule_timestep(step) if (t_override is None or not self.share_t) else t_override

        total = zero
        parts = []
        if self.scene_use:
            l, info = self._scene_loss(renderers, raster_imgs, text_prompt, t,
                                       negative_prompt, grad_scale, out_size, dtype)
            total = total + l
            parts.append(info)
        if self.local_use:
            l, info = self._local_loss(renderers, t, negative_prompt, grad_scale,
                                       out_size, dtype, step)
            total = total + l
            parts.append(info)

        total = total * self.weight
        info = " gSDS[" + " ".join(parts) + "]" if parts else ""
        if self.log_every > 0 and step % self.log_every == 0:
            self.printer(f"[GlobalSDS] step {step} loss={float(total.item()):.4f}{info}")
        return total, info
