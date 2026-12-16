# GlyphTune

**Controlling Stroke Deformation for Chinese Semantic Typography**

GlyphTune stylizes selected strokes of a Chinese character with editable Bézier paths. A reference glyph, its stroke masks and centerlines, and prompts for the scene and its roles guide the optimization. The preview composites the edited strokes with the fixed strokes from the reference glyph.

<img src="examples/da/大_full.png" alt="Hand-drawn reference glyph 大" width="180">

The included example uses a hand-drawn **大**. The left and right descending strokes are assigned to wheat and fern respectively. The horizontal stroke stays fixed in the preview.

## Quick start

Set up Python, CUDA, DiffVG and the Stable Diffusion 2.1 Base checkpoint. [Installation](INSTALL.md)

Run from the repository root on Linux with a CUDA-capable GPU. The reference smoke run uses an RTX 3090 with 24 GB of VRAM.

```bash
python svgdreamer.py x=ink_demo
```

The demo uses seed 42, a 600-pixel canvas, 160 editable paths and 1,000 optimization steps. Its run directory is `logs/da/SVGDreamer-*/sd42-vpsd-ink-P160-RePath/`.

| Output | Contents |
| --- | --- |
| `all_particles.png` | Full-character preview with the fixed horizontal stroke |
| `finetune_final_p0.svg` | Editable Bézier paths for the selected strokes |
| `finetune_final_p0_s2.svg`, `finetune_final_p0_s3.svg` | Per-stroke exports for strokes with assigned paths |
| `selected_strokes_mask.png` | Combined target mask for the selected strokes |

Use a short run to check that the renderer, model and guidance are working.

```bash
python svgdreamer.py x=ink_demo x.vpsd.num_iter=3 \
  x.global_sds.warmup=0 x.global_sds.log_every=1 save_step=1 \
  x.path_reinit.freq=1 x.path_reinit.stop_step=3
```

Three steps are enough to check file creation and guidance logs. Use the full run to evaluate stylization quality.

## Use your own glyph

Use the [demo configuration](conf/x/ink_demo.yaml) as a template and place your case directory outside `examples/da`. Supply a grayscale `*_full.png`, one `region_stroke_<index>.png` per stroke, and a `region_info.json` following the [example schema](examples/da/region_info.json). Use black foreground and white background, a shared 600 × 600 canvas, 1-based stroke indices and `[x, y]` centerline coordinates. Keep `mask_path` entries in `region_info.json` relative to that file.

Set `x.mask_init.stroke_select.strokes_dir` and `strokes`, and provide the scene prompt and each role's `name`, `prompt` and `mask_path` under `x.global_sds`. Multiple strokes can serve one role by supplying their combined role mask. You can use [combine_stroke_masks.py](combine_stroke_masks.py) to build that mask. For a custom YAML saved under `conf/x/`, pass its basename as `x=<name>`.

## Implementation

- **Structure-Preserving Deformation Regularization (SPDR)** uses support-aware path initialization, control-point placement, centerline and branch coverage, and foreground and gap regularization. [Initialization](svgdreamer/painter/innovative_init.py) · [Losses](svgdreamer/painter/loss.py)
- **Path-Selective Score Distillation (PSSD)** assigns paths to role masks and applies local masked SDS to each role's rendered subset. It runs alongside global VSD and scene-wide SDS. [Guidance](svgdreamer/painter/global_sds.py) · [Optimization loop](svgdreamer/pipelines/SVGDreamer_pipeline.py)
- Set `x.global_sds.local.use=false` to run this demo with the scene-wide guidance and SPDR still enabled.

This release provides the optimizer, demo inputs and a single-character recipe. Its demo settings exercise the core methods on the bundled glyph. See the dependency and source attributions for license terms. [Third-party notices](THIRD_PARTY_NOTICES.md)
