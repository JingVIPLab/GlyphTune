# GlyphTune: Controlling Stroke Deformation for Chinese Semantic Typography

**Kunchong Shi** · **Jing Zhang** (corresponding author)<br>
East China University of Science and Technology, Shanghai, China

[Quick start](#quick-start) · [Use your own glyph](#use-your-own-glyph) · [Paper results](#paper-results) · [Installation](INSTALL.md)

GlyphTune turns selected strokes of a Chinese character into objects while keeping the character recognizable. You supply a reference glyph, choose which strokes should depict each object, and describe the scene. GlyphTune optimizes editable Bézier paths and exports the redesigned strokes as SVG components.

![Five GlyphTune results from Figure 1 showing maple leaves in 枫, a mushroom in 菇, two soldiers in 卒, a fox in 狐, and a stove in 炉](glyphtune-examples.png)

*Figure 1 from the paper. In 卒, the two 人-shaped groups become soldiers. The surrounding strokes stay in place so that the character remains legible.*

## How it works

The same paths receive geometric constraints from the reference glyph and semantic guidance from a diffusion model.

- **Structure-Preserving Deformation Regularization (SPDR)** guides [path initialization](svgdreamer/painter/innovative_init.py) and [deformation](svgdreamer/painter/loss.py) at three levels. Point constraints guide control points toward the selected strokes. Skeleton constraints keep ink along stroke centerlines and branches. Region constraints limit how much ink spreads into the gaps between strokes.
- **Path-Selective Score Distillation (PSSD)** uses the role masks you provide to decide which paths depict each object. Before a local update, control points vote for the masks they fall inside. GlyphTune [renders each role separately](svgdreamer/painter/global_sds.py) and applies masked score distillation using that role’s prompt. Each local loss directly updates only the paths selected for that role.

The [optimization loop](svgdreamer/pipelines/SVGDreamer_pipeline.py) combines these local updates with global variational score distillation (VSD) and scene-level score distillation sampling (SDS). After optimization, GlyphTune composites the fixed strokes into the full-character preview.

## Quick start

Clone the repository and follow the [installation guide](INSTALL.md) to set up Python 3.10, PyTorch, CUDA, DiffVG, and Stable Diffusion 2.1 Base on Linux. The demo loads the model from `./checkpoints/sd21b` by default. Set `GLYPHTUNE_MODEL` to use an existing local Diffusers directory.

```bash
git clone https://github.com/JingVIPLab/GlyphTune.git
cd GlyphTune
```

### Try the bundled 大 example

The [demo configuration](conf/x/ink_demo.yaml) pairs a hand-drawn **大** with the scene prompt *“A wheat stalk on the left and a fern frond on the right.”*

| Reference | Stroke 1 · 横 | Stroke 2 · 撇 | Stroke 3 · 捺 |
| :---: | :---: | :---: | :---: |
| <img src="examples/da/大_full.png" alt="Reference character 大" width="110"> | <img src="examples/da/region_stroke_1.png" alt="Horizontal stroke" width="110"> | <img src="examples/da/region_stroke_2.png" alt="Left-falling stroke" width="110"> | <img src="examples/da/region_stroke_3.png" alt="Right-falling stroke" width="110"> |
| Input glyph | Fixed in preview | Wheat stalk | Fern frond |

Run the demo from the repository root. It uses seed 42 and optimizes 160 paths on a 600 × 600 canvas for 1,000 iterations. Scene and role SDS start after a 150-step warm-up.

```bash
python svgdreamer.py x=ink_demo
```

For a three-step installation check, skip the warm-up and inspect the guidance logs and output files. Use the full run to judge visual quality.

```bash
python svgdreamer.py x=ink_demo x.vpsd.num_iter=3 \
  x.global_sds.warmup=0 x.global_sds.log_every=1 save_step=1 \
  x.path_reinit.freq=1 x.path_reinit.stop_step=3
```

### Inspect the outputs

Open `logs/da/SVGDreamer-*/sd42-vpsd-ink-P160-RePath/` after the run.

| File | What it contains |
| --- | --- |
| `all_particles.png` | Full-character preview, including the fixed horizontal stroke |
| `finetune_final_p0.svg` | Editable paths for the two selected strokes only |
| `finetune_final_p0_s2.svg`, `finetune_final_p0_s3.svg` | Individual stroke exports, created when the stroke has assigned paths |
| `selected_strokes_mask.png` | Combined input mask for strokes 2 and 3 |

To see what role guidance contributes, run the same example with PSSD disabled. This keeps SPDR, global VSD, and scene SDS active.

```bash
python svgdreamer.py x=ink_demo x.global_sds.local.use=false
```

## Use your own glyph

1. **Prepare the reference.** Follow the [example directory](examples/da). Use a grayscale `*_full.png` and one `region_stroke_<index>.png` per stroke, all with black foreground on a white 600 × 600 canvas. Number strokes from 1. In [`region_info.json`](examples/da/region_info.json), store each relative `mask_path` and the ordered `[x, y]` centerline coordinates in `medians`.
2. **Select the editable strokes.** Copy [`conf/x/ink_demo.yaml`](conf/x/ink_demo.yaml) to `conf/x/my_glyph.yaml`. Under `mask_init.stroke_select`, set `strokes_dir` to your case directory and `strokes` to the list of editable stroke indices.
3. **Describe the scene and roles.** Set `global_sds.scene.prompt` for the full scene. For each object, add a `name`, `prompt`, and `mask_path` under `global_sds.local.regions`. If one object spans several strokes, [combine their masks](combine_stroke_masks.py) and use the combined mask for that role.
4. **Run your configuration** with `python svgdreamer.py x=my_glyph`.

## Paper results

These results come from Table I of the paper. The release includes the optimizer and the 大 demo. It does not include the full evaluation set or the six adapted baselines.

| Method | OCR (%) ↑ | G-CLIP ↑ | G-BLIP ↑ | R-BLIP ↑ |
| :--- | ---: | ---: | ---: | ---: |
| SVGDreamer | 46.30 | 22.09 | 39.28 | 36.67 |
| OracleFusion | 61.11 | 19.36 | 35.57 | 36.80 |
| Word-As-Image | **74.07** | 17.98 | 33.23 | 34.98 |
| CLIPDraw | 72.22 | 21.84 | 36.75 | 35.93 |
| DS-Fusion | 40.74 | 21.15 | 38.49 | 36.45 |
| ScDiff | 46.30 | 21.80 | 39.21 | 36.72 |
| **GlyphTune** | 53.70 | **22.18** | **39.52** | **37.45** |

**OCR** measures exact character recognition with EasyOCR. **G-CLIP** and **G-BLIP** compare the complete glyph with the scene prompt. **R-BLIP** compares crops of the complete glyph with their role prompts. All three similarity scores are scaled by 100.

GlyphTune achieved the highest mean scores on the three alignment metrics and improved OCR over ScDiff by **7.40 percentage points**. Word-As-Image achieved the highest OCR accuracy.

## Acknowledgments

GlyphTune builds on SVGDreamer and uses DiffVG for differentiable rendering. See [third-party notices](THIRD_PARTY_NOTICES.md) for source credits and license terms.
