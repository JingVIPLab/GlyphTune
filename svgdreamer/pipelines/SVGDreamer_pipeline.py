# -*- coding: utf-8 -*-
# Copyright (c) XiMing Xing. All rights reserved.
# Author: XiMing Xing
# Description:
import os
import pathlib
from PIL import Image
from typing import AnyStr, Union, Tuple, List

import cv2
import cairosvg
import omegaconf
import numpy as np
from tqdm.auto import tqdm
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
import torchvision
from torchvision import transforms
from skimage.color import rgb2gray

from svgdreamer.libs import ModelState, get_optimizer
from svgdreamer.painter import CompPainter, CompPainterOptimizer, xing_loss_fn, Painter, PainterOptimizer, \
    CosineWithWarmupLRLambda, VectorizedParticleSDSPipeline, DiffusionPipeline, MaskShapeLoss, ControlPointMaskLoss, SDFMaskShapeLoss, OverflowPenaltyLoss, MaskColorContrastLoss, MultiRegionShapeLoss, MultiRegionControlPointLoss, NegativeSpaceRepulsionLoss, SkeletonBranchPreservationLoss, MediansGuidedSkeletonLoss
from svgdreamer.token2attn.attn_control import EmptyControl, AttentionStore
from svgdreamer.token2attn.ptp_utils import view_images
from svgdreamer.utils.plot import plot_img, plot_couple, plot_attn, save_image
from svgdreamer.utils import init_tensor_with_color, AnyPath, mkdir
from svgdreamer.svgtools import merge_svg_files, is_valid_svg
from svgdreamer.diffusers_warp import model2res
from svgdreamer.diffvg_warp import structured_export  # noqa: F401  (monkey-patches DiffVGState.save_structured_svg)

import ImageReward as RM


class SVGDreamerPipeline(ModelState):


    def _emit_per_stroke_svgs(self, renderer, out_template, tag=""):
        """Cache stroke masks (load once) and call renderer.save_per_stroke_svgs."""
        if not hasattr(self, "_selected_stroke_indices") or not self._selected_stroke_indices:
            return None
        try:
            if not hasattr(self, "_selected_stroke_masks_cache") or self._selected_stroke_masks_cache is None:
                self._selected_stroke_masks_cache = {}
                import os as _os, json as _json
                from PIL import Image as _PILI
                _mask_cfg = getattr(self.x_cfg, "mask_init", None)
                _stroke_sel = _mask_cfg.get("stroke_select") if (_mask_cfg is not None and hasattr(_mask_cfg, "get")) else None
                _strokes_dir = _stroke_sel.get("strokes_dir") if _stroke_sel is not None else None
                if _strokes_dir:
                    _rinfo_path = _os.path.join(str(_strokes_dir), "region_info.json")
                    _info = {}
                    if _os.path.exists(_rinfo_path):
                        with open(_rinfo_path) as _f:
                            _info = _json.load(_f)
                    for _sid in self._selected_stroke_indices:
                        _key = "stroke_{}".format(_sid)
                        _mp = None
                        if _key in _info:
                            _rel = _info[_key].get("mask_path", "")
                            _cand = _os.path.join(str(_strokes_dir), _os.path.basename(_rel))
                            _mp = _cand if _os.path.exists(_cand) else (_rel if _os.path.exists(_rel) else None)
                        else:
                            _cand = _os.path.join(str(_strokes_dir), "region_stroke_{}.png".format(_sid))
                            _mp = _cand if _os.path.exists(_cand) else None
                        if _mp:
                            _img = _PILI.open(_mp).convert("L").resize(
                                (self.im_size, self.im_size), _PILI.LANCZOS)
                            self._selected_stroke_masks_cache[int(_sid)] = (np.array(_img) < 128)
            if self._selected_stroke_masks_cache:
                _counts = renderer.save_per_stroke_svgs(out_template, self._selected_stroke_masks_cache)
                if tag:
                    self.print(f"[structured_svg] {tag} per-stroke counts={_counts}")
                return _counts
        except Exception as _e:
            self.print(f"[structured_svg] {tag} fail: {_e}")
        return None
    def __init__(self, args):
        # assert
        assert args.x.style in ["iconography", "pixelart", "low-poly", "painting", "sketch", "ink"]
        args.skip_sive = True if args.x.style in ["pixelart", "low-poly"] else args.skip_sive
        # assert args.x.vpsd.n_particle >= args.x.vpsd.vsd_n_particle
        if args.x.vpsd.vsd_n_particle > args.x.vpsd.n_particle: args.x.vpsd.vsd_n_particle = args.x.vpsd.n_particle
        # assert args.x.vpsd.n_particle >= args.x.vpsd.phi_n_particle
        if args.x.vpsd.phi_n_particle > args.x.vpsd.n_particle: args.x.vpsd.phi_n_particle = args.x.vpsd.n_particle
        assert args.x.vpsd.n_phi_sample >= 1

        logdir_ = f"sd{args.seed}" \
                  f"-{'vpsd' if args.skip_sive else 'sive'}" \
                  f"-{args.x.style}" \
                  f"-P{args.x.num_paths}" \
                  f"{'-RePath' if args.x.path_reinit.use else ''}"
        super().__init__(args, log_path_suffix=logdir_)

        """SIVE log dirs"""
        self.sive_attn_dir = self.result_path / "SIVE_attn_logs"
        self.mask_dir = self.result_path / "SIVE_mask_logs"
        self.sive_init_dir = self.result_path / "SIVE_init_logs"
        self.sive_final_dir = self.result_path / "SIVE_final_logs"
        # fg dir
        self.fg_png_logs_dir = self.result_path / "SIVE_fg_png_logs"
        self.fg_svg_logs_dir = self.result_path / "SIVE_fg_svg_logs"
        # bg dir
        self.bg_png_logs_dir = self.result_path / "SIVE_bg_png_logs"
        self.bg_svg_logs_dir = self.result_path / "SIVE_bg_svg_logs"
        # refine
        self.refine_dir = self.result_path / "SIVE_refine_logs"
        self.refine_png_dir = self.result_path / "SIVE_refine_png_logs"
        self.refine_svg_dir = self.result_path / "SIVE_refine_svg_logs"
        """VPSD log dirs"""
        self.ft_png_logs_dir = self.result_path / "VPSD_png_logs"
        self.ft_png_individual_logs_dir = self.result_path / "VPSD_png_individual_logs"
        self.ft_svg_logs_dir = self.result_path / "VPSD_svg_logs"
        self.reinit_dir = self.result_path / "VPSD_reinit_logs"
        self.ft_init_dir = self.result_path / "VPSD_init_logs"
        self.phi_samples_dir = self.result_path / "VPSD_phi_sampling_logs"

        mkdir([self.sive_attn_dir, self.mask_dir, self.fg_png_logs_dir, self.fg_svg_logs_dir,
               self.sive_final_dir, self.refine_dir, self.refine_png_dir, self.refine_svg_dir,
               self.bg_png_logs_dir, self.bg_svg_logs_dir, self.sive_init_dir, self.reinit_dir,
               self.ft_init_dir, self.phi_samples_dir, self.ft_png_logs_dir, self.ft_svg_logs_dir,
               self.ft_png_individual_logs_dir])

        # make video log
        self.make_video = self.args.mv
        if self.make_video:
            self.frame_idx = 0
            self.frame_log_dir = self.result_path / "frame_logs"
            self.frame_log_dir.mkdir(parents=True, exist_ok=True)

        # torch Generator seed
        self.g_device = torch.Generator(device=self.device).manual_seed(args.seed)

        # for convenience
        self.style = self.x_cfg.style
        self.im_size = self.x_cfg.image_size
        self.sive_cfg = self.x_cfg.sive
        self.sive_optim = self.x_cfg.sive_stage_optim
        self.vpsd_cfg = self.x_cfg.vpsd
        self.vpsd_optim = self.x_cfg.vpsd_stage_optim

    def painterly_rendering(self, text_prompt: str, target_file: AnyPath = None):
        # log prompts
        self.print(f"prompt: {text_prompt}")
        self.print(f"neg_prompt: {self.args.neg_prompt}\n")

        if self.args.skip_sive:
            # mode 1: optimization with VPSD from scratch
            self.print("optimization with VPSD from scratch...")
            input_svg_path: AnyPath = None
            input_images = None
        elif target_file is not None:
            # mode 2: load the SVG file and use VPSD finetune it (skip SIVE)
            assert pathlib.Path(target_file).exists() and is_valid_svg(target_file)
            self.print(f"load svg from {target_file} ...")
            self.print(f"SVG fine-tuning via VPSD...")
            input_svg_path: AnyPath = target_file
            img_path = (self.result_path / "init_image.png").as_posix()
            cairosvg.svg2png(url=input_svg_path.as_posix(), write_to=img_path)
            input_images = self.target_file_preprocess(img_path)
            self.x_cfg.coord_init = 'sparse'
        else:
            # mode 3: SIVE + VPSD
            input_svg_path, input_images = self.SIVE_stage(text_prompt)
            self.print("SVG fine-tuning via VPSD...")

        self.VPSD_stage(text_prompt, init_svg_path=input_svg_path, init_image=input_images)
        self.close(msg="painterly rendering complete.")

    def SIVE_stage(self, text_prompt: str):
        # Init diffusion model
        pipeline = DiffusionPipeline(self.x_cfg.sive_model_cfg, self.args.diffuser, self.device)

        merged_svg_paths = []
        merged_images = []

        successful_particles = 0
        cur_idx = 0

        while successful_particles < self.vpsd_cfg.n_particle:
            if cur_idx >= self.vpsd_cfg.n_particle + 10:  # max attempts
                self.print(f"Reached maximum attempts ({cur_idx}). "
                           f"Only processed {successful_particles} particles successfully.")
                break

            self.print(f"Processing particle {cur_idx} "
                       f"(successful so far: {successful_particles}/{self.vpsd_cfg.n_particle})")
            select_sample_path = self.result_path / f'select_sample_{cur_idx}.png'
            # Generate sample and attention map
            fg_attn_map, bg_attn_map, controller = self.extract_ldm_attn(cur_idx,
                                                                         self.x_cfg.sive_model_cfg,
                                                                         pipeline,
                                                                         text_prompt,
                                                                         select_sample_path,
                                                                         self.sive_cfg.attn_cfg,
                                                                         self.im_size,
                                                                         self.args.token_ind)
            # Load selected file
            select_img = self.target_file_preprocess(select_sample_path.as_posix())
            self.print(f"load target file from: {select_sample_path.as_posix()}")

            # Get objects by attention map
            fg_img, bg_img, fg_mask, bg_mask = self.extract_object(cur_idx, select_img, fg_attn_map, bg_attn_map,
                                                                   tau=self.sive_cfg.mask_tau)
            # self.print(f"fg_img shape: {fg_img.shape}, bg_img: {bg_img.shape}")

            # Background rendering
            self.print(f"-> Background rendering: ")
            bg_render_path = self.component_rendering(tag=f'{cur_idx}_bg',
                                                      prompt=text_prompt,
                                                      target_img=bg_img,
                                                      mask=bg_mask,
                                                      attention_map=bg_attn_map,
                                                      canvas_size=(self.im_size, self.im_size),
                                                      render_cfg=self.sive_cfg.bg,
                                                      optim_cfg=self.sive_optim,
                                                      log_png_dir=self.bg_png_logs_dir,
                                                      log_svg_dir=self.bg_svg_logs_dir)
            if bg_render_path == 0:
                self.print(f"Background rendering failed for particle {cur_idx}, trying next particle")
                cur_idx += 1
                continue

            # Foreground rendering
            self.print(f"-> Foreground rendering: ")
            fg_render_path = self.component_rendering(tag=f'{cur_idx}_fg',
                                                      prompt=text_prompt,
                                                      target_img=fg_img,
                                                      mask=fg_mask,
                                                      attention_map=fg_attn_map,
                                                      canvas_size=(self.im_size, self.im_size),
                                                      render_cfg=self.sive_cfg.fg,
                                                      optim_cfg=self.sive_optim,
                                                      log_png_dir=self.fg_png_logs_dir,
                                                      log_svg_dir=self.fg_svg_logs_dir)
            if fg_render_path == 0:
                self.print(f"Foreground rendering failed for particle {cur_idx}, trying next particle")
                cur_idx += 1
                continue

            successful_particles += 1
            cur_idx += 1

            # Merge foreground and background
            merged_svg_path = self.result_path / f'SIVE_render_final_{cur_idx}.svg'
            merge_svg_files(
                svg_path_1=bg_render_path,
                svg_path_2=fg_render_path,
                merge_type='simple',
                output_svg_path=merged_svg_path.as_posix(),
                out_size=(self.im_size, self.im_size)
            )

            # Foreground and background refinement
            # Note: you are not allowed to add further paths here
            if self.sive_cfg.tog.reinit:
                self.print("-> Enable vector graphic refinement:")
                merged_svg_path = self.refine_rendering(tag=f'{cur_idx}_refine',
                                                        prompt=text_prompt,
                                                        target_img=select_img,
                                                        canvas_size=(self.im_size, self.im_size),
                                                        render_cfg=self.sive_cfg.tog,
                                                        optim_cfg=self.sive_optim,
                                                        init_svg_path=merged_svg_path)

            # Postprocess: svg-to-png & to tensor
            merged_png_path = self.result_path / f'SIVE_render_final_{cur_idx}.png'
            cairosvg.svg2png(url=merged_svg_path.as_posix(), write_to=merged_png_path.as_posix())
            merged_svg_paths.append(merged_svg_path)  # collect paths
            merged_images.append(self.target_file_preprocess(merged_png_path))

            # Clear attention recorder
            controller.reset()

            self.print(f"Vector Particle {cur_idx} Rendering End...\n")

        # Free the VRAM
        del pipeline
        torch.cuda.empty_cache()
        # Update paths
        self.x_cfg.num_paths = self.sive_cfg.bg.num_paths + self.sive_cfg.fg.num_paths

        return merged_svg_paths, merged_images

    def component_rendering(self,
                            tag: str,
                            prompt: AnyPath,
                            target_img: torch.Tensor,
                            mask: Union[np.ndarray, None],
                            attention_map: Union[np.ndarray, None],
                            canvas_size: Tuple[int, int],
                            render_cfg: omegaconf.DictConfig,
                            optim_cfg: omegaconf.DictConfig,
                            log_png_dir: pathlib.Path,
                            log_svg_dir: pathlib.Path):

        # set path_schedule
        path_schedule = self.get_path_schedule(render_cfg.path_schedule,
                                               render_cfg.schedule_each,
                                               render_cfg.num_paths)
        if render_cfg.style == 'pixelart':
            path_schedule = [render_cfg.grid]
        self.print(f"path_schedule: {path_schedule}")

        # for convenience
        n_iter = render_cfg.num_iter
        style = render_cfg.style
        trainable_bg = render_cfg.optim_bg
        total_step = len(path_schedule) * n_iter

        # set renderer
        renderer = CompPainter(style,
                               target_img,
                               canvas_size,
                               render_cfg.num_segments,
                               render_cfg.segment_init,
                               render_cfg.radius,
                               render_cfg.grid,
                               render_cfg.width,
                               device=self.device,
                               attn_init=render_cfg.use_attn_init and attention_map is not None,
                               attention_map=attention_map,
                               attn_prob_tau=render_cfg.softmax_tau)

        if attention_map is not None:
            # init fist control points by attention_map
            attn_thresh, select_inds = renderer.attn_init_points(num_paths=sum(path_schedule), mask=mask)
            # Warning: attention map failure
            if len(select_inds) == 0: return 0

            # log attention, just once
            plot_attn(attention_map, attn_thresh, target_img, select_inds,
                      (self.sive_attn_dir / f"attention_{tag}_map.jpg").as_posix())
        else:
            # init fist control points by GT
            renderer.component_wise_path_init(pred=None, init_type=render_cfg.coord_init)

        optimizer_list = [
            CompPainterOptimizer(renderer, style, n_iter, optim_cfg, trainable_bg)
            for _ in range(len(path_schedule))
        ]

        pathn_record = []
        loss_weight_keep = 0
        step = 0
        loss_weight = 1
        with tqdm(initial=step, total=total_step, disable=not self.accelerator.is_main_process) as pbar:
            for path_idx, pathn in enumerate(path_schedule):
                # record path
                pathn_record.append(pathn)
                # init graphic
                img = renderer.init_image(num_paths=pathn)
                plot_img(img, self.sive_init_dir, fname=f"{tag}_init_img_{path_idx}")
                # rebuild optimizer
                optimizer_list[path_idx].init_optimizers(pid_delta=int(path_idx * pathn))

                pbar.write(f"=> adding {pathn} paths, n_path: {sum(pathn_record)}, "
                           f"n_point: {len(renderer.get_point_params())}, "
                           f"n_width: {len(renderer.get_width_params())}, "
                           f"n_color: {len(renderer.get_color_params())}")

                for t in range(n_iter):
                    raster_img = renderer.get_image(step=t).to(self.device)

                    if render_cfg.use_distance_weighted_loss and style == "iconography":
                        loss_weight = renderer.calc_distance_weight(loss_weight_keep)

                    # reconstruction loss
                    if style == "pixelart":
                        loss_recon = torch.nn.functional.l1_loss(raster_img, target_img)
                    else:
                        if render_cfg.use_distance_weighted_loss:
                            # UDF loss
                            loss_recon = ((raster_img - target_img) ** 2)
                            loss_recon = (loss_recon.sum(1) * loss_weight).mean()
                        else:
                            loss_recon = F.mse_loss(raster_img, target_img)

                    # Xing Loss for Self-Interaction Problem
                    loss_xing = torch.tensor(0.)
                    if style == "iconography":
                        loss_xing = xing_loss_fn(renderer.get_point_params()) * render_cfg.xing_loss_weight

                    # total loss
                    loss = loss_recon + loss_xing

                    lr_str = ""
                    for k, lr in optimizer_list[path_idx].get_lr().items():
                        lr_str += f"{k}_lr: {lr:.4f}, "

                    pbar.set_description(
                        lr_str +
                        f"L_total: {loss.item():.4f}, "
                        f"L_recon: {loss_recon.item():.4f}, "
                        f"L_xing: {loss_xing.item():.4e}"
                    )

                    # optimization
                    for i in range(path_idx + 1):
                        optimizer_list[i].zero_grad_()

                    loss.backward()

                    for i in range(path_idx + 1):
                        optimizer_list[i].step_()

                    renderer.clip_curve_shape()

                    if render_cfg.lr_schedule:
                        for i in range(path_idx + 1):
                            optimizer_list[i].update_lr()

                    if step % self.args.save_step == 0 and self.accelerator.is_main_process:
                        plot_couple(target_img,
                                    raster_img,
                                    step,
                                    prompt=prompt,
                                    output_dir=log_png_dir.as_posix(),
                                    fname=f"{tag}_iter{step}")
                        renderer.save_svg(log_svg_dir / f"{tag}_svg_iter{step}.svg")

                    step += 1
                    pbar.update(1)

                if render_cfg.use_distance_weighted_loss and style == "iconography":
                    loss_weight_keep = loss_weight.detach().cpu().numpy() * 1
                # calc center
                renderer.component_wise_path_init(raster_img)

        # end LIVE
        final_svg_fpth = self.sive_final_dir / f"{tag}_final_render.svg"
        renderer.save_svg(final_svg_fpth)

        return final_svg_fpth

    def refine_rendering(self,
                         tag: str,
                         prompt: str,
                         target_img: torch.Tensor,
                         canvas_size: Tuple[int, int],
                         render_cfg: omegaconf.DictConfig,
                         optim_cfg: omegaconf.DictConfig,
                         init_svg_path: str):
        # init renderer
        content_renderer = CompPainter(self.style,
                                       target_img,
                                       path_svg=init_svg_path,
                                       canvas_size=canvas_size,
                                       device=self.device)
        # init graphic
        img = content_renderer.init_image()
        plot_img(img, self.refine_dir, fname=f"{tag}_before_refined")

        n_iter = render_cfg.num_iter
        self.print(f"Total iters: {n_iter}")

        # build painter optimizer
        optimizer = CompPainterOptimizer(content_renderer, self.style, n_iter, optim_cfg)
        # init optimizer
        optimizer.init_optimizers()

        self.print(f"=> n_point: {len(content_renderer.get_point_params())}, "
                   f"n_width: {len(content_renderer.get_width_params())}, "
                   f"n_color: {len(content_renderer.get_color_params())}")

        step = 0
        with tqdm(initial=step, total=n_iter, disable=not self.accelerator.is_main_process) as pbar:
            for t in range(n_iter):
                raster_img = content_renderer.get_image(step=t).to(self.device)

                loss_recon = F.mse_loss(raster_img, target_img)

                lr_str = ""
                for k, lr in optimizer.get_lr().items():
                    lr_str += f"{k}_lr: {lr:.4f}, "

                pbar.set_description(lr_str + f"L_refine: {loss_recon.item():.4f}")

                # optimization
                optimizer.zero_grad_()
                loss_recon.backward()
                optimizer.step_()

                content_renderer.clip_curve_shape()

                if step % self.args.save_step == 0 and self.accelerator.is_main_process:
                    plot_couple(target_img,
                                raster_img,
                                step,
                                prompt=prompt,
                                output_dir=self.refine_png_dir.as_posix(),
                                fname=f"{tag}_iter{step}")
                    content_renderer.save_svg(self.refine_svg_dir / f"{tag}_svg_iter{step}.svg")

                step += 1
                pbar.update(1)

        # update current svg
        content_renderer.save_svg(init_svg_path)
        # save
        img = content_renderer.get_image()
        plot_img(img, self.refine_dir, fname=f"{tag}_refined")

        return init_svg_path

    def VPSD_stage(self,
                   text_prompt: AnyStr,
                   init_svg_path: Union[List[AnyPath], AnyPath] = None,
                   init_image: Union[List[torch.Tensor], torch.Tensor] = None):
        # print(f"self.vpsd_cfg.use: {self.vpsd_cfg.use}")
        if self.vpsd_cfg.use is False:
            return

        # for convenience
        guidance_cfg = self.x_cfg.vpsd
        sd_model_cfg = self.x_cfg.vpsd_model_cfg
        n_particle = guidance_cfg.n_particle
        total_step = guidance_cfg.num_iter
        path_reinit = self.x_cfg.path_reinit

        # ===== phi 情感解耦（affect_only）：从全局 cfg 读取已在入口解析好的情感 prompt =====
        emotion_cfg = self.args.get("emotion", {}) if hasattr(self.args, "get") else getattr(self.args, "emotion", {})
        affect_phi = bool(emotion_cfg.get("affect_phi", False)) if emotion_cfg else False
        affect_prompt = (emotion_cfg.get("affect_prompt") or "").strip() if (emotion_cfg and affect_phi) else ""
        affect_warmup_steps = int(emotion_cfg.get("affect_warmup_steps", 0)) if emotion_cfg else 0
        affect_scale = float(emotion_cfg.get("affect_scale", 0.0)) if emotion_cfg else 0.0
        if affect_prompt:
            _mode = f"explicit λ_a={affect_scale}" if affect_scale > 0 else "phi-swap(弱)"
            self.print(f"[Emotion] 情感解耦已启用 | y_a: {affect_prompt} | warmup: {affect_warmup_steps} | mode: {_mode}")

        # ========== 掩码初始化配置（可选：选笔画 -> 自动合成mask） ==========
        # 提前执行：让用户尽早看到是否成功合成mask（也避免加载大模型后才发现配置错误）
        mask_cfg = getattr(self.x_cfg, 'mask_init', None)
        # 仅用于可视化：完整字形mask叠加配置（不影响优化）
        fullmask_vis_tensor = None  # [1,1,H,W] float in {0,1}
        fullmask_vis_cfg = None
        if mask_cfg is not None:
            stroke_sel = mask_cfg.get('stroke_select') if hasattr(mask_cfg, 'get') else None
            if stroke_sel is not None and stroke_sel.get('use', False):
                try:
                    from pathlib import Path
                    from importlib.util import spec_from_file_location, module_from_spec

                    # 从当前文件一路向上搜索仓库根目录下的 combine_stroke_masks.py
                    combiner_path = None
                    for parent in Path(__file__).resolve().parents:
                        cand = parent / "combine_stroke_masks.py"
                        if cand.exists():
                            combiner_path = cand
                            break
                    if combiner_path is None:
                        raise FileNotFoundError(
                            f"combine_stroke_masks.py not found when searching parents of {Path(__file__).resolve()}"
                        )

                    spec = spec_from_file_location("stroke_mask_combiner", combiner_path.as_posix())
                    mod = module_from_spec(spec)
                    assert spec and spec.loader
                    spec.loader.exec_module(mod)

                    strokes_dir = stroke_sel.get('strokes_dir')
                    strokes = stroke_sel.get('strokes')

                    # ── CLIP 自动选笔画 ──────────────────────────────────────
                    auto_sel_cfg = stroke_sel.get('auto_select') if hasattr(stroke_sel, 'get') else None
                    if (strokes is None or strokes == '') and \
                            auto_sel_cfg is not None and auto_sel_cfg.get('use', False):
                        if strokes_dir is None:
                            raise ValueError(
                                "x.mask_init.stroke_select.auto_select 需要提供 strokes_dir"
                            )
                        # 动态加载 score_strokes 模块
                        scorer_path = None
                        for parent in Path(__file__).resolve().parents:
                            cand = parent / "score_strokes.py"
                            if cand.exists():
                                scorer_path = cand
                                break
                        if scorer_path is None:
                            raise FileNotFoundError("score_strokes.py not found in repo")
                        from importlib.util import spec_from_file_location as _sfl, module_from_spec as _mfs
                        _spec = _sfl("score_strokes", scorer_path.as_posix())
                        _scorer = _mfs(_spec)
                        _spec.loader.exec_module(_scorer)

                        top_k = int(auto_sel_cfg.get('top_k', 1))
                        dev = str(auto_sel_cfg.get('device', 'auto'))
                        sel_method = str(auto_sel_cfg.get('method', 'clip'))
                        sel_model_id = auto_sel_cfg.get('model_id')
                        # 若 diffusion_attn 未手动指定 model_id，尝试从 vpsd_model_cfg 自动推断
                        if sel_method == 'diffusion_attn' and not sel_model_id:
                            try:
                                sel_model_id = str(self.x_cfg.vpsd_model_cfg.model_id)
                            except Exception:
                                pass
                        # 注意力热图保存目录（diffusion_attn 时自动启用，保存 4 张可视化图）
                        save_attn_map = auto_sel_cfg.get('save_attn_map')
                        if not save_attn_map and sel_method == 'diffusion_attn':
                            save_attn_map = (self.result_path / "attn_vis").as_posix()

                        ranked = _scorer.score_strokes(
                            strokes_dir=str(strokes_dir),
                            prompt=text_prompt,
                            method=sel_method,
                            device=dev,
                            top_k=top_k,
                            verbose=True,
                            model_id=sel_model_id,
                            noise_timestep=int(auto_sel_cfg.get('noise_timestep', 500)),
                            attn_res=int(auto_sel_cfg.get('attn_res', 16)),
                            save_attn_map=save_attn_map,
                        )
                        strokes = [idx for idx, _ in ranked]
                        self.print(
                            f"[auto_select/{sel_method}] 自动选笔画: {strokes} "
                            f"(scores: {[round(sc, 4) for _, sc in ranked]})"
                        )

                    if strokes_dir is None or strokes is None:
                        raise ValueError("x.mask_init.stroke_select 需要同时提供 strokes_dir 与 strokes")

                    out_path = stroke_sel.get('output_path')
                    if out_path is None:
                        out_path = (self.result_path / "selected_strokes_mask.png").as_posix()

                    # strokes 既支持字符串("1,2"/"1-3,6")，也支持Hydra列表([1,2])
                    if isinstance(strokes, (list, tuple, omegaconf.ListConfig)):
                        stroke_indices = []
                        for it in list(strokes):
                            if isinstance(it, (int, float)) and int(it) == it:
                                stroke_indices.append(int(it))
                            else:
                                stroke_indices.extend(mod._parse_strokes_arg(str(it)))
                        stroke_indices = sorted(set(stroke_indices))
                    else:
                        stroke_indices = mod._parse_strokes_arg(str(strokes))

                    region_info = os.path.join(str(strokes_dir), "region_info.json")
                    if os.path.exists(region_info):
                        mask_paths = mod._mask_paths_from_region_info(region_info, str(strokes_dir), stroke_indices)
                    else:
                        mask_paths = mod._mask_paths_from_dir(str(strokes_dir), stroke_indices)

                    combined = mod.combine_masks(mask_paths, canvas_size=self.im_size)
                    Image.fromarray(combined).save(out_path)

                    # 写回 mask_cfg，使后续初始化与loss都能复用
                    mask_cfg.mask_path = out_path
                    mask_cfg.use = True
                    # 保存选中的笔画索引，供topology init等后续使用
                    self._selected_stroke_indices = stroke_indices
                    self.print(f"[stroke_select] 已合成选笔画mask: {out_path} (strokes={stroke_indices})")

                    # ===== 仅用于显示：叠加"其他笔画"的mask（完整mask减去正在生成的笔画） =====
                    disp_cfg = stroke_sel.get('display') if hasattr(stroke_sel, 'get') else None
                    if disp_cfg is not None and disp_cfg.get('use', False):
                        # 自动寻找 *_full.png
                        full_mask_path = disp_cfg.get('full_mask_path')
                        if full_mask_path is None:
                            try:
                                cand = list(Path(str(strokes_dir)).glob("*_full.png"))
                                if len(cand) > 0:
                                    full_mask_path = cand[0].as_posix()
                            except Exception:
                                full_mask_path = None

                        if full_mask_path is not None and os.path.exists(str(full_mask_path)):
                            from PIL import Image as PILImage
                            import numpy as _np
                            # 1. 加载完整mask
                            mimg = PILImage.open(str(full_mask_path)).convert("L").resize(
                                (self.im_size, self.im_size), PILImage.LANCZOS
                            )
                            marr_full = _np.array(mimg, dtype=_np.uint8)
                            # 黑色区域为内部（与 MaskCoordInit 一致）
                            minv = float(marr_full.min())
                            maxv = float(marr_full.max())
                            if maxv - minv < 1e-6:
                                # 全黑/全白都没意义，跳过
                                self.print(f"[stroke_select.display] full_mask 无有效对比度，跳过: {full_mask_path}")
                            else:
                                m01_full = (_np.where(marr_full < 128, 1.0, 0.0)).astype(_np.float32)
                                
                                # 2. 加载被选中的笔画mask（正在生成的部分，需要从显示中排除）
                                selected_mask_combined = _np.zeros((self.im_size, self.im_size), dtype=_np.float32)
                                try:
                                    # 使用之前合成的 selected_strokes_mask.png（就是正在生成的笔画）
                                    if os.path.exists(out_path):
                                        sel_img = PILImage.open(out_path).convert("L").resize(
                                            (self.im_size, self.im_size), PILImage.LANCZOS
                                        )
                                        sel_arr = _np.array(sel_img, dtype=_np.uint8)
                                        selected_mask_combined = (_np.where(sel_arr < 128, 1.0, 0.0)).astype(_np.float32)
                                except Exception as e:
                                    self.print(f"[stroke_select.display] 加载selected_strokes_mask失败，将显示完整mask: {e}")
                                
                                # 3. 从完整mask中减去选中笔画 → 得到"其他笔画"的mask
                                other_strokes_mask = _np.clip(m01_full - selected_mask_combined, 0.0, 1.0)
                                
                                # 4. 只显示"其他笔画"的mask
                                fullmask_vis_tensor = torch.from_numpy(other_strokes_mask).to(self.device).unsqueeze(0).unsqueeze(0)
                                fullmask_vis_cfg = disp_cfg
                                self.print(f"[stroke_select.display] 将叠加'其他笔画'的mask用于显示（已排除笔画{stroke_indices}）: {full_mask_path}")
                        else:
                            self.print(f"[stroke_select.display] 找不到 full_mask_path，跳过叠加显示")
                except Exception as e:
                    self.print(f"[stroke_select] 合成选笔画mask失败，将回退到原 mask_init.mask_path: {e}")

        # init VPSD
        pipeline = VectorizedParticleSDSPipeline(
            sd_model_cfg, self.args.diffuser, guidance_cfg, self.device, self.dtype)
        
        # 初始化区域Attention控制器（如果启用）
        region_attn_cfg = getattr(self.x_cfg, 'region_attention', None)
        if region_attn_cfg is not None and region_attn_cfg.get('use', False):
            from svgdreamer.token2attn.attn_control import RegionAttentionControl
            
            # 构建区域配置
            region_configs = []
            for region in region_attn_cfg.get('regions', []):
                region_config = {
                    "name": region.get('name', f'region_{len(region_configs)}'),
                    "mask": region.get('mask_path'),  # 传入路径，由控制器加载
                    "tokens": list(region.get('tokens', [])),
                    "weight": region.get('weight', 2.0)
                }
                region_configs.append(region_config)
            
            if len(region_configs) > 0:
                controller = RegionAttentionControl(
                    prompts=[text_prompt],
                    region_configs=region_configs,
                    tokenizer=pipeline.tokenizer,
                    device=self.device,
                    canvas_size=self.im_size,
                    attn_res=region_attn_cfg.get('attn_res', 16)
                )
                pipeline.set_region_attention_controller(controller)
                self.print(f"[区域Attention] 已启用，共 {len(region_configs)} 个区域")
            else:
                self.print(f"[区域Attention] 配置为空，跳过")
        
        # init reward model
        reward_model = None
        if guidance_cfg.phi_ReFL:
            reward_model = RM.load("ImageReward-v1.0", device=self.device, download_root=self.x_cfg.reward_path)

        # create svg renderer
        if isinstance(init_svg_path, List):  # mode 3
            renderers = [self.load_renderer(init_path) for init_path in init_svg_path]
        elif isinstance(init_svg_path, (str, pathlib.Path, os.PathLike)):  # mode 2
            renderers = [self.load_renderer(init_svg_path) for _ in range(n_particle)]
            init_image = [init_image] * n_particle
        else:  # mode 1
            renderers = [self.load_renderer(init_svg_path) for _ in range(n_particle)]
            if self.x_cfg.color_init == 'rand':  # randomly init
                init_img = torch.randn(1, 3, self.im_size, self.im_size)
            else:  # specified color
                init_img = init_tensor_with_color(self.x_cfg.color_init, 1, self.im_size, self.im_size)
                self.print(f"color: {self.x_cfg.color_init}")
            plot_img(init_img, self.result_path, fname='target_img')
            init_image = [init_img] * n_particle

        # initialize the particles
        # 支持掩码形状约束初始化（mask / hierarchical）
        for render, gt_ in zip(renderers, init_image):
            if mask_cfg is not None and mask_cfg.get('use', False):
                # 检测初始化方法
                init_method = mask_cfg.get('method', 'mask')  # 默认为'mask'，新增'hierarchical'
                
                if init_method == 'hierarchical':
                    # 分层渐进初始化
                    hierarchical_cfg = mask_cfg.get('hierarchical', {})
                    
                    # 尝试自动查找region_info.json
                    region_info_path = hierarchical_cfg.get('region_info_path')
                    if region_info_path is None and mask_cfg.get('stroke_select', {}).get('strokes_dir'):
                        # 从stroke_select配置中推断
                        strokes_dir = mask_cfg['stroke_select']['strokes_dir']
                        candidate = os.path.join(strokes_dir, 'region_info.json')
                        if os.path.exists(candidate):
                            region_info_path = candidate
                            self.print(f"[hierarchical] 自动找到region_info.json: {region_info_path}")
                    
                    render.component_wise_path_init(
                        gt=gt_, pred=None,
                        init_type='hierarchical',
                        mask_path=mask_cfg.get('mask_path'),
                        mask_invert=mask_cfg.get('invert', False),
                        region_info_path=region_info_path,
                        hierarchical_skeleton_ratio=hierarchical_cfg.get('skeleton_ratio', 0.65),
                        hierarchical_body_ratio=hierarchical_cfg.get('body_ratio', 0.35)
                    )
                elif init_method == 'topology':
                    # SVG拓扑初始化
                    topology_cfg = mask_cfg.get('topology', {})
                    
                    # 从stroke_select中提取汉字和笔画索引
                    stroke_select_cfg = mask_cfg.get('stroke_select', {})
                    character = topology_cfg.get('character', stroke_select_cfg.get('character', ''))
                    
                    # 笔画索引：优先使用topology配置，否则从已选笔画推断
                    stroke_indices = topology_cfg.get('stroke_indices')
                    if stroke_indices is None and hasattr(self, '_selected_stroke_indices'):
                        stroke_indices = self._selected_stroke_indices
                    if stroke_indices is None:
                        # fallback: 从stroke_select的strokes字段获取
                        strokes_str = stroke_select_cfg.get('strokes', '')
                        if strokes_str:
                            stroke_indices = [int(s.strip()) for s in str(strokes_str).split(',')]
                    
                    if not character or not stroke_indices:
                        self.print(f"[topology] 缺少character或stroke_indices，回退到mask初始化")
                        render.component_wise_path_init(
                            gt=gt_, pred=None,
                            init_type='mask',
                            mask_path=mask_cfg.get('mask_path'),
                            mask_invert=mask_cfg.get('invert', False),
                        )
                    else:
                        self.print(f"[topology] 使用SVG拓扑初始化: char='{character}', strokes={stroke_indices}")
                        render.component_wise_path_init(
                            gt=gt_, pred=None,
                            init_type='topology',
                            topology_character=character,
                            topology_stroke_indices=stroke_indices,
                            topology_max_segments=topology_cfg.get('max_segments', None),
                            topology_hanzi_data_path=topology_cfg.get('hanzi_data_path', None),
                        )
                else:
                    # 传统mask初始化
                    render.component_wise_path_init(
                        gt=gt_, pred=None, 
                        init_type='mask',
                        mask_path=mask_cfg.get('mask_path'),
                        mask_invert=mask_cfg.get('invert', False),
                        mask_sample_method=mask_cfg.get('sample_method', 'uniform'),
                        mask_edge_weight=mask_cfg.get('edge_weight', 0.0)
                    )
            else:
                render.component_wise_path_init(gt=gt_, pred=None, init_type=self.x_cfg.coord_init)

        # log init images
        for i, r in enumerate(renderers):
            init_imgs = r.init_image(num_paths=self.x_cfg.num_paths)
            plot_img(init_imgs, self.ft_init_dir, fname=f"init_img_stage_two_{i}")

        # init renderer optimizer
        optimizers = []
        for renderer in renderers:
            optim_ = PainterOptimizer(renderer,
                                      self.style,
                                      guidance_cfg.num_iter,
                                      self.vpsd_optim,
                                      self.x_cfg.trainable_bg)
            optim_.init_optimizers()
            optimizers.append(optim_)

        # init phi_model optimizer
        phi_optimizer = get_optimizer('adamW',
                                      pipeline.phi_params,
                                      guidance_cfg.phi_lr,
                                      guidance_cfg.phi_optim)
        # init phi_model lr scheduler
        phi_scheduler = None
        schedule_cfg = guidance_cfg.phi_schedule
        if schedule_cfg.use:
            phi_lr_lambda = CosineWithWarmupLRLambda(num_steps=schedule_cfg.total_step,
                                                     warmup_steps=schedule_cfg.warmup_steps,
                                                     warmup_start_lr=schedule_cfg.warmup_start_lr,
                                                     warmup_end_lr=schedule_cfg.warmup_end_lr,
                                                     cosine_end_lr=schedule_cfg.cosine_end_lr)
            phi_scheduler = LambdaLR(phi_optimizer, lr_lambda=phi_lr_lambda, last_epoch=-1)

        self.print(f"-> Painter point Params: {len(renderers[0].get_point_parameters())}")
        self.print(f"-> Painter color Params: {len(renderers[0].get_color_parameters())}")
        self.print(f"-> Painter width Params: {len(renderers[0].get_width_parameters())}")

        # 初始化Mask Shape Loss（如果启用）
        # 支持四重约束：控制点位置 + 整体形状 + 外溢惩罚 + 颜色对比
        mask_shape_loss_fn_instance = None
        control_point_mask_loss_fn = None
        overflow_penalty_loss_fn = None
        mask_color_contrast_loss_fn = None
        mask_loss_cfg = getattr(self.x_cfg, 'mask_shape_loss', None)
        if mask_loss_cfg is not None and mask_loss_cfg.get('use', False):
            mask_path = mask_loss_cfg.get('mask_path')
            if mask_path is None and mask_cfg is not None:
                # 如果没有单独指定mask_path，使用初始化时的mask
                mask_path = mask_cfg.get('mask_path')
            
            if mask_path is not None:
                # 1. 控制点位置约束（微观层面）
                use_control_point = mask_loss_cfg.get('use_control_point', True)
                if use_control_point:
                    control_point_mask_loss_fn = ControlPointMaskLoss(
                        mask_path=mask_path,
                        canvas_size=self.im_size,
                        device=self.device,
                        invert=mask_loss_cfg.get('invert', False)
                    )
                    cp_weight = mask_loss_cfg.get('control_point_weight', 0.5)
                    self.print(f"[ControlPointMaskLoss] 已启用控制点位置约束")
                    self.print(f"[ControlPointMaskLoss] 权重: {cp_weight}")
                
                # 2. 形状loss（宏观层面）
                use_shape_loss = mask_loss_cfg.get('use_shape_loss', True)
                if use_shape_loss:
                    shape_loss_type = mask_loss_cfg.get('shape_loss_type', 'sdf')
                    
                    if shape_loss_type == 'sdf':
                        # 新方法：基于SDF的形状loss（推荐！）
                        mask_shape_loss_fn_instance = SDFMaskShapeLoss(
                            mask_path=mask_path,
                            canvas_size=self.im_size,
                            device=self.device,
                            invert=mask_loss_cfg.get('invert', False),
                            smooth=mask_loss_cfg.get('smooth', 1e-6),
                            outside_constraint_strength=mask_loss_cfg.get('outside_constraint_strength', 2.0)
                        )
                        self.print(f"[SDFMaskShapeLoss] 已启用SDF形状约束Loss（推荐）")
                    else:
                        # 旧方法：基于occupancy比较
                        mask_shape_loss_fn_instance = MaskShapeLoss(
                            mask_path=mask_path,
                            canvas_size=self.im_size,
                            device=self.device,
                            loss_type=shape_loss_type,
                            invert=mask_loss_cfg.get('invert', False),
                            smooth=mask_loss_cfg.get('smooth', 1e-6)
                        )
                        self.print(f"[MaskShapeLoss] 已启用形状约束Loss")
                        self.print(f"[MaskShapeLoss] Loss类型: {shape_loss_type}")
                    
                    shape_weight = mask_loss_cfg.get('shape_loss_weight', 20.0)
                    self.print(f"[ShapeLoss] 权重: {shape_weight}")
                
                # 3. 外溢惩罚loss（专门处理外溢问题）
                use_overflow_penalty = mask_loss_cfg.get('use_overflow_penalty', True)
                if use_overflow_penalty:
                    overflow_penalty_loss_fn = OverflowPenaltyLoss(
                        mask_path=mask_path,
                        canvas_size=self.im_size,
                        device=self.device,
                        invert=mask_loss_cfg.get('invert', False)
                    )
                    overflow_weight = mask_loss_cfg.get('overflow_penalty_weight', 50.0)
                    penalty_strength = mask_loss_cfg.get('overflow_penalty_strength', 1.0)
                    self.print(f"[OverflowPenaltyLoss] 已启用外溢惩罚Loss（专门处理外溢）")
                    self.print(f"[OverflowPenaltyLoss] 权重: {overflow_weight}, 惩罚强度: {penalty_strength}")
                
                # 4. 颜色对比loss（让mask内部颜色深，外部颜色浅，便于观察）
                use_color_contrast = mask_loss_cfg.get('use_color_contrast', True)
                if use_color_contrast:
                    mask_color_contrast_loss_fn = MaskColorContrastLoss(
                        mask_path=mask_path,
                        canvas_size=self.im_size,
                        device=self.device,
                        invert=mask_loss_cfg.get('invert', False),
                        target_inside_brightness=mask_loss_cfg.get('target_inside_brightness', 0.2),
                        target_outside_brightness=mask_loss_cfg.get('target_outside_brightness', 0.9)
                    )
                    color_contrast_weight = mask_loss_cfg.get('color_contrast_weight', 10.0)
                    self.print(f"[MaskColorContrastLoss] 已启用颜色对比Loss（便于观察mask）")
                    self.print(f"[MaskColorContrastLoss] 权重: {color_contrast_weight}")
                    self.print(f"[MaskColorContrastLoss] 内部目标亮度: {mask_loss_cfg.get('target_inside_brightness', 0.2)}")
                    self.print(f"[MaskColorContrastLoss] 外部目标亮度: {mask_loss_cfg.get('target_outside_brightness', 0.9)}")

        # ========== 5. 多区域形状约束（双/多字母生成） ==========
        multi_region_shape_loss_fn = None
        multi_region_cp_loss_fn = None
        multi_region_cfg = getattr(self.x_cfg, 'multi_region_constraint', None)
        if multi_region_cfg is not None and multi_region_cfg.get('use', False):
            region_configs = multi_region_cfg.get('regions', [])
            if len(region_configs) > 0:
                # 多区域形状loss
                if multi_region_cfg.get('use_shape_loss', True):
                    multi_region_shape_loss_fn = MultiRegionShapeLoss(
                        region_configs=region_configs,
                        canvas_size=self.im_size,
                        device=self.device
                    )
                    self.print(f"[MultiRegionShapeLoss] 已启用多区域形状约束，共 {len(region_configs)} 个区域")
                
                # 多区域控制点约束
                if multi_region_cfg.get('use_control_point', True):
                    multi_region_cp_loss_fn = MultiRegionControlPointLoss(
                        region_configs=region_configs,
                        canvas_size=self.im_size,
                        device=self.device
                    )
                    self.print(f"[MultiRegionControlPointLoss] 已启用多区域控制点约束")

        # ========== 6. 负空间骨架排斥约束（解决拓扑合并问题） ==========
        # 当选择多个不连通的笔画时（如"柜"字的第6、7笔），防止扩散模型在笔画间隙生成纹理
        negative_space_repulsion_loss_fn = None
        if mask_cfg is not None:
            stroke_sel = mask_cfg.get('stroke_select') if hasattr(mask_cfg, 'get') else None
            if stroke_sel is not None and stroke_sel.get('use', False):
                ns_cfg = stroke_sel.get('negative_space_repulsion') if hasattr(stroke_sel, 'get') else None
                if ns_cfg is not None and ns_cfg.get('use', False):
                    try:
                        from pathlib import Path
                        import json
                        
                        strokes_dir = stroke_sel.get('strokes_dir')
                        strokes = stroke_sel.get('strokes')
                        
                        # 解析笔画索引
                        if isinstance(strokes, (list, tuple, omegaconf.ListConfig)):
                            stroke_indices = [int(s) for s in strokes]
                        else:
                            # 解析字符串格式 "1,2" 或 "1-3,6"
                            stroke_indices = []
                            for part in str(strokes).split(','):
                                part = part.strip()
                                if '-' in part:
                                    start, end = map(int, part.split('-'))
                                    stroke_indices.extend(range(start, end + 1))
                                else:
                                    stroke_indices.append(int(part))
                        
                        # 如果只选了一个笔画，不需要负空间排斥
                        if len(stroke_indices) < 2:
                            self.print(f"[NegativeSpaceRepulsion] 只选择了 {len(stroke_indices)} 个笔画，跳过（需要至少2个笔画）")
                        else:
                            # 加载每个选中笔画的独立mask
                            region_info_path = os.path.join(str(strokes_dir), "region_info.json")
                            stroke_mask_paths = []
                            
                            if os.path.exists(region_info_path):
                                with open(region_info_path, 'r', encoding='utf-8') as f:
                                    region_info = json.load(f)
                                for idx in stroke_indices:
                                    stroke_key = f"stroke_{idx}"
                                    if stroke_key in region_info:
                                        mask_path = region_info[stroke_key].get('mask_path')
                                        if mask_path:
                                            # 处理相对路径
                                            if not os.path.isabs(mask_path):
                                                mask_path = os.path.join(str(strokes_dir), os.path.basename(mask_path))
                                            if os.path.exists(mask_path):
                                                stroke_mask_paths.append(mask_path)
                            else:
                                # 直接查找文件
                                for idx in stroke_indices:
                                    mask_path = os.path.join(str(strokes_dir), f"region_stroke_{idx}.png")
                                    if os.path.exists(mask_path):
                                        stroke_mask_paths.append(mask_path)
                            
                            if len(stroke_mask_paths) >= 2:
                                negative_space_repulsion_loss_fn = NegativeSpaceRepulsionLoss(
                                    stroke_masks=stroke_mask_paths,
                                    canvas_size=self.im_size,
                                    device=self.device,
                                    gap_dilation_kernel=ns_cfg.get('gap_dilation_kernel', 5),
                                    skeleton_weight_decay=ns_cfg.get('skeleton_weight_decay', 0.03),
                                    boundary_buffer=ns_cfg.get('boundary_buffer', 3),
                                    skeleton_penalty_multiplier=ns_cfg.get('skeleton_penalty_multiplier', 5.0),
                                    quadratic_penalty_weight=ns_cfg.get('quadratic_penalty_weight', 2.0),
                                    min_gap_distance=ns_cfg.get('min_gap_distance', 3),
                                    max_gap_distance=ns_cfg.get('max_gap_distance', 40),
                                    exponential_penalty_weight=ns_cfg.get('exponential_penalty_weight', 1.5),
                                    hard_threshold=ns_cfg.get('hard_threshold', 0.2)
                                )
                                
                                # 可视化间隙分析结果（调试用）
                                if ns_cfg.get('visualize', True):
                                    vis_path = (self.result_path / "negative_space_analysis.png").as_posix()
                                    negative_space_repulsion_loss_fn.visualize_gap_analysis(vis_path)
                                
                                self.print(f"[NegativeSpaceRepulsion] 已启用负空间骨架排斥")
                                self.print(f"[NegativeSpaceRepulsion] 笔画数: {len(stroke_mask_paths)}, 权重: {ns_cfg.get('weight', 30.0)}")
                            else:
                                self.print(f"[NegativeSpaceRepulsion] 找到的笔画mask不足2个，跳过")
                    except Exception as e:
                        self.print(f"[NegativeSpaceRepulsion] 初始化失败: {e}")
                        import traceback
                        traceback.print_exc()

        # ========== 7. 骨架-分支保持约束（解决笔画被拉断） ==========
        skeleton_branch_loss_fn = None
        if mask_loss_cfg is not None and mask_loss_cfg.get('use', False):
            sb_cfg = mask_loss_cfg.get('skeleton_branch_preservation', None)
            if sb_cfg is not None and sb_cfg.get('use', False):
                sb_mask_path = None
                if mask_loss_cfg.get('mask_path') is not None:
                    sb_mask_path = mask_loss_cfg.get('mask_path')
                elif mask_cfg is not None and mask_cfg.get('mask_path') is not None:
                    sb_mask_path = mask_cfg.get('mask_path')

                if sb_mask_path is not None:
                    try:
                        skeleton_branch_loss_fn = SkeletonBranchPreservationLoss(
                            mask_path=sb_mask_path,
                            canvas_size=self.im_size,
                            device=self.device,
                            invert=mask_loss_cfg.get('invert', False),
                            skeleton_weight_decay=sb_cfg.get('skeleton_weight_decay', 0.05),
                            skeleton_dilation=sb_cfg.get('skeleton_dilation', 3),
                            branch_dilation=sb_cfg.get('branch_dilation', 5),
                            branch_min_neighbors=sb_cfg.get('branch_min_neighbors', 3),
                            smooth=mask_loss_cfg.get('smooth', 1e-6)
                        )
                        self.print(f"[SkeletonBranchPreservationLoss] 已启用骨架-分支保持约束")
                        self.print(f"[SkeletonBranchPreservationLoss] 权重: {sb_cfg.get('weight', 15.0)}")
                    except Exception as e:
                        self.print(f"[SkeletonBranchPreservationLoss] 初始化失败: {e}")

        # ========== 7b. Medians 精确骨架引导约束（创新：使用真实书写路径） ==========
        medians_guided_loss_fn = None
        if mask_loss_cfg is not None and mask_loss_cfg.get('use', False):
            mg_cfg = mask_loss_cfg.get('medians_guided_skeleton', None)
            if mg_cfg is not None and mg_cfg.get('use', False):
                # 从 mask_cfg 的 stroke_select 中获取 strokes_dir 和 stroke_indices
                try:
                    _strokes_dir = mg_cfg.get('strokes_dir', None)
                    _indices_raw = mg_cfg.get('stroke_indices', None)
                    # 回退：从 mask_cfg.stroke_select 中读取
                    if _strokes_dir is None and mask_cfg is not None:
                        ss = mask_cfg.get('stroke_select') if hasattr(mask_cfg, 'get') else None
                        if ss is not None:
                            _strokes_dir = ss.get('strokes_dir', None)
                            if _indices_raw is None:
                                _indices_raw = ss.get('strokes', None)
                    if _strokes_dir is not None and _indices_raw is not None:
                        if isinstance(_indices_raw, (list, tuple, omegaconf.ListConfig)):
                            _stroke_indices = [int(s) for s in _indices_raw]
                        else:
                            # 解析字符串如 '1,2,3'
                            _stroke_indices = [int(x.strip()) for x in str(_indices_raw).split(',')]
                        medians_guided_loss_fn = MediansGuidedSkeletonLoss(
                            canvas_size=self.im_size,
                            device=self.device,
                            strokes_dir=_strokes_dir,
                            stroke_indices=_stroke_indices,
                            sigma=mg_cfg.get('sigma', 8.0),
                            endpoint_sigma=mg_cfg.get('endpoint_sigma', 6.0),
                            endpoint_weight_multiplier=mg_cfg.get('endpoint_weight_multiplier', 3.0),
                            smooth=mask_loss_cfg.get('smooth', 1e-6)
                        )
                        self.print(f"[MediansGuidedSkeletonLoss] 已启用 medians 精确骨架引导约束")
                        self.print(f"[MediansGuidedSkeletonLoss] 笔画: {_stroke_indices}, sigma={mg_cfg.get('sigma', 8.0)}")
                    else:
                        self.print("[MediansGuidedSkeletonLoss] 缺少 strokes_dir/stroke_indices，已跳过")
                except Exception as e:
                    self.print(f"[MediansGuidedSkeletonLoss] 初始化失败: {e}")
                    import traceback; traceback.print_exc()

        L_reward = torch.tensor(0.)

        # Optional global SDS: no import, allocation or RNG use when disabled.
        global_sds = None
        if self.x_cfg.get('global_sds', {}).get('use', False):
            from svgdreamer.painter.global_sds import GlobalSDSModule
            global_sds = GlobalSDSModule.from_cfg(
                self.x_cfg, renderers, pipeline, self.device,
                style=self.style, log_dir=self.result_path, printer=self.print)

        self.step = 0  # reset global step
        self.print(f"Total Optimization Steps: {total_step}")
        self.print(f"Particles: {n_particle}, Paths: {self.x_cfg.num_paths}, Style: {self.style}")
        with tqdm(initial=self.step, total=total_step, 
                  disable=not self.accelerator.is_main_process,
                  desc="VPSD优化",
                  unit="step",
                  ncols=120,
                  bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
                  ) as pbar:
            while self.step < total_step:
                # set particles
                particles = [renderer.get_image() for renderer in renderers]
                raster_imgs = torch.cat(particles, dim=0)

                if self.make_video and (self.step % self.args.framefreq == 0 or self.step == total_step - 1):
                    plot_img(raster_imgs, self.frame_log_dir, fname=f"iter{self.frame_idx}")
                    self.frame_idx += 1

                L_guide, grad, latents, t_step = pipeline.variational_score_distillation(
                    raster_imgs.to(self.weight_dtype),
                    self.step,
                    prompt=[text_prompt],
                    negative_prompt=self.args.neg_prompt,
                    grad_scale=guidance_cfg.grad_scale,
                    enhance_particle=guidance_cfg.particle_aug,
                    im_size=model2res(sd_model_cfg.model_id),
                    affect_prompt=([affect_prompt] if affect_prompt else None),
                    affect_warmup_steps=affect_warmup_steps,
                    affect_scale=affect_scale
                )

                # Xing Loss for Self-Interaction Problem
                L_add = torch.tensor(0.)
                if self.style == "iconography" or self.x_cfg.xing_loss.use:
                    for r in renderers:
                        L_add += xing_loss_fn(r.get_point_parameters()) * self.x_cfg.xing_loss.weight

                # Mask Shape Loss - 多重约束：控制点位置 + 整体形状 + 外溢惩罚 + 颜色对比 + 骨架分支保持
                L_mask_control_point = torch.tensor(0., device=self.device)
                L_mask_shape = torch.tensor(0., device=self.device)
                L_overflow = torch.tensor(0., device=self.device)
                L_color_contrast = torch.tensor(0., device=self.device)
                L_skeleton_branch = torch.tensor(0., device=self.device)
                L_medians_guided = torch.tensor(0., device=self.device)
                outside_info = ""
                shape_info = ""
                overflow_info = ""
                color_info = ""
                skeleton_branch_info = ""
                medians_guided_info = ""
                
                # 1. 控制点位置约束（微观层面：确保控制点在mask内）
                if control_point_mask_loss_fn is not None:
                    cp_weight = mask_loss_cfg.get('control_point_weight', 0.5)
                    total_outside = 0
                    total_pts = 0
                    
                    for r in renderers:
                        point_params = r.get_point_parameters()
                        loss_val, outside_count, num_points = control_point_mask_loss_fn(
                            point_params, 
                            penalty_type=mask_loss_cfg.get('penalty_type', 'soft')
                        )
                        L_mask_control_point += loss_val
                        total_outside += outside_count
                        total_pts += num_points
                    
                    L_mask_control_point = L_mask_control_point / len(renderers) * cp_weight
                    outside_info = f" CP:{L_mask_control_point.item():.3f}(Out:{total_outside}/{total_pts})"
                
                # 2. 形状loss（宏观层面：确保渲染后的整体形状与mask相似）
                if mask_shape_loss_fn_instance is not None:
                    shape_weight = mask_loss_cfg.get('shape_loss_weight', 20.0)
                    for particle_img in particles:
                        L_mask_shape += mask_shape_loss_fn_instance(particle_img)
                    L_mask_shape = L_mask_shape / len(particles) * shape_weight
                    shape_info = f" Shape:{L_mask_shape.item():.3f}"
                
                # 3. 【重点】外溢惩罚loss（专门处理外溢问题）
                if overflow_penalty_loss_fn is not None:
                    overflow_weight = mask_loss_cfg.get('overflow_penalty_weight', 50.0)
                    penalty_strength = mask_loss_cfg.get('overflow_penalty_strength', 1.0)
                    total_overflow_ratio = 0.0
                    
                    for particle_img in particles:
                        overflow_loss, overflow_ratio = overflow_penalty_loss_fn(
                            particle_img,
                            penalty_strength=penalty_strength
                        )
                        L_overflow += overflow_loss
                        total_overflow_ratio += overflow_ratio
                    
                    L_overflow = L_overflow / len(particles) * overflow_weight
                    avg_overflow_ratio = total_overflow_ratio / len(particles)
                    overflow_info = f" Overflow:{L_overflow.item():.3f}({avg_overflow_ratio:.1%})"
                
                # 4. 颜色对比loss（让mask内部颜色深，外部颜色浅，便于观察）
                if mask_color_contrast_loss_fn is not None:
                    color_contrast_weight = mask_loss_cfg.get('color_contrast_weight', 10.0)
                    total_inside_brightness = 0.0
                    total_outside_brightness = 0.0
                    
                    for particle_img in particles:
                        color_loss, details = mask_color_contrast_loss_fn(
                            particle_img,
                            return_details=True
                        )
                        L_color_contrast += color_loss
                        total_inside_brightness += details['inside_brightness']
                        total_outside_brightness += details['outside_brightness']
                    
                    L_color_contrast = L_color_contrast / len(particles) * color_contrast_weight
                    avg_inside_brightness = total_inside_brightness / len(particles)
                    avg_outside_brightness = total_outside_brightness / len(particles)
                    color_info = f" Color:{L_color_contrast.item():.3f}(In:{avg_inside_brightness:.2f}/Out:{avg_outside_brightness:.2f})"
                
                # 5. 多区域形状约束（双/多字母生成）
                L_multi_region_shape = torch.tensor(0., device=self.device)
                L_multi_region_cp = torch.tensor(0., device=self.device)
                multi_region_info = ""
                
                if multi_region_shape_loss_fn is not None:
                    mr_shape_weight = multi_region_cfg.get('shape_weight', 30.0)
                    for particle_img in particles:
                        mr_loss, mr_details = multi_region_shape_loss_fn(particle_img, return_details=True)
                        L_multi_region_shape += mr_loss
                    L_multi_region_shape = L_multi_region_shape / len(particles) * mr_shape_weight
                    
                    # 构建详细信息
                    region_loss_str = " ".join([f"{k}:{v['overflow_ratio']:.1%}" for k, v in mr_details.items()])
                    multi_region_info += f" MR_Shape:{L_multi_region_shape.item():.3f}({region_loss_str})"
                
                if multi_region_cp_loss_fn is not None:
                    mr_cp_weight = multi_region_cfg.get('control_point_weight', 1.0)
                    for r in renderers:
                        point_params = r.get_point_parameters()
                        mr_cp_loss, mr_cp_stats = multi_region_cp_loss_fn(point_params)
                        L_multi_region_cp += mr_cp_loss
                    L_multi_region_cp = L_multi_region_cp / len(renderers) * mr_cp_weight
                    multi_region_info += f" MR_CP:{L_multi_region_cp.item():.3f}"
                
                # 6. 【创新点】负空间骨架排斥约束（解决拓扑合并问题）
                L_negative_space = torch.tensor(0., device=self.device)
                negative_space_info = ""
                
                if negative_space_repulsion_loss_fn is not None:
                    ns_cfg = mask_cfg.get('stroke_select', {}).get('negative_space_repulsion', {})
                    ns_weight = ns_cfg.get('weight', 100.0)
                    total_gap_fill_ratio = 0.0
                    total_skeleton_fill_ratio = 0.0
                    
                    for particle_img in particles:
                        ns_loss, ns_details = negative_space_repulsion_loss_fn(
                            particle_img,
                            return_details=True
                        )
                        L_negative_space += ns_loss
                        total_gap_fill_ratio += ns_details['gap_fill_ratio']
                        total_skeleton_fill_ratio += ns_details['skeleton_fill_ratio']
                    
                    L_negative_space = L_negative_space / len(particles) * ns_weight
                    avg_gap_fill = total_gap_fill_ratio / len(particles)
                    avg_skeleton_fill = total_skeleton_fill_ratio / len(particles)
                    negative_space_info = f" NegSpace:{L_negative_space.item():.3f}(Gap:{avg_gap_fill:.1%},Skel:{avg_skeleton_fill:.1%})"

                # 7. 骨架-分支保持约束（重点防止笔画拉断）
                if skeleton_branch_loss_fn is not None:
                    sb_cfg = mask_loss_cfg.get('skeleton_branch_preservation', {}) if mask_loss_cfg is not None else {}
                    sb_weight = sb_cfg.get('weight', 15.0)
                    sb_branch_weight = sb_cfg.get('branch_loss_weight', 2.0)
                    total_skel_fill = 0.0
                    total_branch_fill = 0.0

                    for particle_img in particles:
                        sb_loss, sb_details = skeleton_branch_loss_fn(
                            particle_img,
                            return_details=True,
                            branch_loss_weight=sb_branch_weight
                        )
                        L_skeleton_branch += sb_loss
                        total_skel_fill += sb_details['skeleton_fill_ratio']
                        total_branch_fill += sb_details['branch_fill_ratio']

                    L_skeleton_branch = L_skeleton_branch / len(particles) * sb_weight
                    avg_skel_fill = total_skel_fill / len(particles)
                    avg_branch_fill = total_branch_fill / len(particles)
                    skeleton_branch_info = f" SkBr:{L_skeleton_branch.item():.3f}(Sk:{avg_skel_fill:.1%},Br:{avg_branch_fill:.1%})"
                
                # 7b. Medians 精确骨架引导约束
                if medians_guided_loss_fn is not None:
                    mg_cfg = mask_loss_cfg.get('medians_guided_skeleton', {}) if mask_loss_cfg is not None else {}
                    mg_weight       = mg_cfg.get('weight', 20.0)
                    mg_cl_w         = mg_cfg.get('centerline_weight', 1.0)
                    mg_ep_w         = mg_cfg.get('endpoint_weight', 1.5)
                    total_cl_fill   = 0.0
                    total_ep_fill   = 0.0

                    for particle_img in particles:
                        mg_loss, mg_details = medians_guided_loss_fn(
                            particle_img,
                            centerline_weight=mg_cl_w,
                            endpoint_weight=mg_ep_w,
                            return_details=True
                        )
                        L_medians_guided += mg_loss
                        total_cl_fill += mg_details['centerline_fill_ratio']
                        total_ep_fill += mg_details['endpoint_fill_ratio']

                    L_medians_guided = L_medians_guided / len(particles) * mg_weight
                    avg_cl  = total_cl_fill / len(particles)
                    avg_ep  = total_ep_fill / len(particles)
                    medians_guided_info = f" MedSkel:{L_medians_guided.item():.3f}(CL:{avg_cl:.1%},EP:{avg_ep:.1%})"

                # 合并所有loss（多重约束 + 多区域约束 + 负空间排斥）
                L_mask_total = L_mask_control_point + L_mask_shape + L_overflow + L_color_contrast + L_multi_region_shape + L_multi_region_cp + L_negative_space + L_skeleton_branch + L_medians_guided
                
                # 应用退火策略（可选）
                if mask_loss_cfg is not None and mask_loss_cfg.get('use_annealing', False):
                    anneal_start = mask_loss_cfg.get('anneal_start', 0)
                    anneal_end = mask_loss_cfg.get('anneal_end', total_step)
                    if self.step >= anneal_start and self.step < anneal_end:
                        progress = (self.step - anneal_start) / (anneal_end - anneal_start)
                        anneal_factor = 1.0 - progress * mask_loss_cfg.get('anneal_ratio', 0.5)
                        L_mask_total = L_mask_total * anneal_factor

                loss = L_guide + L_add + L_mask_total
                global_sds_info = ""
                if global_sds is not None:
                    L_global_sds, global_sds_info = global_sds.step_loss(
                        renderers=renderers, step=self.step, text_prompt=text_prompt,
                        negative_prompt=self.args.neg_prompt,
                        grad_scale=guidance_cfg.grad_scale,
                        out_size=model2res(sd_model_cfg.model_id),
                        t_override=t_step, raster_imgs=raster_imgs,
                        dtype=self.weight_dtype)
                    if L_global_sds is not None:
                        loss = loss + L_global_sds

                # optimization
                for opt_ in optimizers:
                    opt_.zero_grad_()
                loss.backward()
                for opt_ in optimizers:
                    opt_.step_()

                # phi_model optimization
                for _ in range(guidance_cfg.phi_update_step):
                    L_lora = pipeline.train_phi_model(latents, guidance_cfg.phi_t, as_latent=True)

                    phi_optimizer.zero_grad()
                    L_lora.backward()
                    phi_optimizer.step()

                # reward learning
                if guidance_cfg.phi_ReFL and self.step % guidance_cfg.phi_sample_step == 0:
                    with torch.no_grad():
                        phi_outputs = []
                        phi_sample_paths = []
                        for idx in range(guidance_cfg.n_phi_sample):
                            phi_output = pipeline.sample(text_prompt,
                                                         num_inference_steps=guidance_cfg.phi_infer_step,
                                                         generator=self.g_device)
                            sample_path = (self.phi_samples_dir / f'iter{idx}.png').as_posix()
                            phi_output.images[0].save(sample_path)
                            phi_sample_paths.append(sample_path)

                            phi_output_np = np.array(phi_output.images[0])
                            phi_outputs.append(phi_output_np)
                        # save all samples
                        view_images(phi_outputs, save_image=True,
                                    num_rows=max(len(phi_outputs) // 6, 1),
                                    fp=self.phi_samples_dir / f'samples_iter{self.step}.png')

                    ranking, rewards = reward_model.inference_rank(text_prompt, phi_sample_paths)
                    self.print(f"ranking: {ranking}, reward score: {rewards}")

                    # ImageReward 在 n=1 时 numpy.tolist() 会返回标量（int/float），这里统一成 list
                    if not isinstance(ranking, (list, tuple)):
                        ranking = [int(ranking)]
                    if not isinstance(rewards, (list, tuple)):
                        rewards = [float(rewards)]

                    for k in range(guidance_cfg.n_phi_sample):
                        phi = self.target_file_preprocess(phi_sample_paths[ranking[k] - 1])
                        L_reward = pipeline.train_phi_model_refl(phi, weight=rewards[k])

                        phi_optimizer.zero_grad()
                        L_reward.backward()
                        phi_optimizer.step()

                # update the learning rate of the phi_model
                if phi_scheduler is not None:
                    phi_scheduler.step()

                # curve regularization
                for r in renderers:
                    r.clip_curve_shape()

                # re-init paths
                if path_reinit.use and self.step % path_reinit.freq == 0 and self.step < path_reinit.stop_step and self.step != 0:
                    for i, r in enumerate(renderers):
                        extra_point_params, extra_color_params, extra_width_params = \
                            r.reinitialize_paths(f"P{i} - Step {self.step}",
                                                 self.reinit_dir / f"reinit-{self.step}_p{i}.svg",
                                                 path_reinit.opacity_threshold,
                                                 path_reinit.area_threshold)
                        optimizers[i].add_params(extra_point_params, extra_color_params, extra_width_params)

                # update lr
                if self.vpsd_optim.lr_schedule:
                    for opt_ in optimizers:
                        opt_.update_lr()

                # log pretrained model lr
                lr_str = ""
                for k, lr in optimizers[0].get_lr().items():
                    lr_str += f"{k}_lr: {lr:.4f}, "
                # log phi model lr
                cur_phi_lr = phi_optimizer.param_groups[0]['lr']
                lr_str += f"phi_lr: {cur_phi_lr:.3e}, "

                # 优化进度条显示，包含步数信息
                progress_pct = (self.step + 1) / total_step * 100
                desc_str = (
                    f"Step:{self.step+1}/{total_step} ({progress_pct:.1f}%) | "
                    f"Loss:{loss.item():.3f} | "
                    f"t:{int(t_step.item()):3d} | "
                    f"LoRA:{L_lora.item():.3f} | "
                    f"lr:{optimizers[0].get_lr().get('pnt', 0):.2f}"
                )
                # 如果启用了mask loss，显示其值
                if control_point_mask_loss_fn is not None or mask_shape_loss_fn_instance is not None or overflow_penalty_loss_fn is not None or mask_color_contrast_loss_fn is not None or skeleton_branch_loss_fn is not None or medians_guided_loss_fn is not None:
                    desc_str += f" | Mask:{L_mask_total.item():.3f}{outside_info}{shape_info}{overflow_info}{color_info}{skeleton_branch_info}{medians_guided_info}"
                # 如果启用了多区域约束，显示其值
                if multi_region_shape_loss_fn is not None or multi_region_cp_loss_fn is not None:
                    desc_str += f"{multi_region_info}"
                # 如果启用了负空间排斥，显示其值
                if negative_space_repulsion_loss_fn is not None:
                    desc_str += f"{negative_space_info}"
                pbar.set_description(desc_str + global_sds_info)
                pbar.set_postfix_str(f"grad:{grad.item():.2e}")

                if self.step % self.args.save_step == 0 and self.accelerator.is_main_process:
                    # save png (grid)
                    raw_fp = self.ft_png_logs_dir / f'iter{self.step}.png'
                    torchvision.utils.save_image(raster_imgs, fp=raw_fp)
                    _individual_imgs = raster_imgs  # 默认用原始图

                    # 仅用于显示：叠加"其他笔画"的mask（黑色填充，不透明）
                    if fullmask_vis_tensor is not None and fullmask_vis_cfg is not None:
                        try:
                            disp_mode = str(fullmask_vis_cfg.get("mode", "outline"))
                            color = fullmask_vis_cfg.get("color", [0, 0, 0])
                            if not isinstance(color, (list, tuple)) or len(color) != 3:
                                color = [0, 0, 0]
                            color_t = torch.tensor([color[0], color[1], color[2]], device=self.device, dtype=raster_imgs.dtype)
                            color_t = (color_t / 255.0).view(1, 3, 1, 1)

                            m = fullmask_vis_tensor.to(dtype=raster_imgs.dtype)  # [1,1,H,W]
                            if disp_mode == "fill":
                                overlay_mask = m
                            else:
                                # outline: morph gradient (dilate-erode)
                                dil = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
                                ero = 1.0 - F.max_pool2d(1.0 - m, kernel_size=3, stride=1, padding=1)
                                overlay_mask = (dil - ero).clamp(0.0, 1.0)

                            overlay_mask = overlay_mask.expand(raster_imgs.shape[0], 1, self.im_size, self.im_size)
                            overlay_mask_3 = overlay_mask.repeat(1, 3, 1, 1)
                            # 直接黑色填充，不使用alpha透明度
                            overlay_imgs = raster_imgs * (1.0 - overlay_mask_3) + color_t * overlay_mask_3
                            overlay_imgs = overlay_imgs.clamp(0.0, 1.0)

                            save_mode = str(fullmask_vis_cfg.get("save_mode", "sidecar"))
                            suffix = str(fullmask_vis_cfg.get("suffix", "_fullmask"))
                            if save_mode == "replace":
                                out_fp = raw_fp
                                _individual_imgs = overlay_imgs  # 个人图与格子图保持一致
                            else:
                                out_fp = self.ft_png_logs_dir / f'iter{self.step}{suffix}.png'
                            torchvision.utils.save_image(overlay_imgs, fp=out_fp)
                        except Exception as e:
                            self.print(f"[stroke_select.display] 叠加fullmask到iter图失败: {e}")

                    # save individual particle images（与格子图保持一致）
                    for _pi in range(_individual_imgs.shape[0]):
                        _ind_fp = self.ft_png_individual_logs_dir / f'iter{self.step}_p{_pi}.png'
                        torchvision.utils.save_image(_individual_imgs[_pi], fp=_ind_fp)

                    # save svg
                    for i, r in enumerate(renderers):
                        r.pretty_save_svg(self.ft_svg_logs_dir / f"svg_iter{self.step}_p{i}.svg")
                        self._emit_per_stroke_svgs(
                            r,
                            str(self.ft_svg_logs_dir / f"svg_iter{self.step}_p{i}_s{{}}.svg"),
                            tag=f"iter{self.step}-p{i}")

                self.step += 1
                pbar.update(1)

        # save final
        for i, r in enumerate(renderers):
            ft_svg_path = self.result_path / f"finetune_final_p{i}.svg"
            r.pretty_save_svg(ft_svg_path)
            self._emit_per_stroke_svgs(
                r,
                str(self.result_path / f"finetune_final_p{i}_s{{}}.svg"),
                tag=f"final-p{i}")
        # save SVGs
        all_fp = self.result_path / f'all_particles.png'
        torchvision.utils.save_image(raster_imgs, fp=all_fp)
        # 仅用于显示：最终预览也叠加"其他笔画"的mask（黑色填充，不透明）
        if fullmask_vis_tensor is not None and fullmask_vis_cfg is not None:
            try:
                disp_mode = str(fullmask_vis_cfg.get("mode", "outline"))
                color = fullmask_vis_cfg.get("color", [0, 0, 0])
                if not isinstance(color, (list, tuple)) or len(color) != 3:
                    color = [0, 0, 0]
                color_t = torch.tensor([color[0], color[1], color[2]], device=self.device, dtype=raster_imgs.dtype)
                color_t = (color_t / 255.0).view(1, 3, 1, 1)

                m = fullmask_vis_tensor.to(dtype=raster_imgs.dtype)  # [1,1,H,W]
                if disp_mode == "fill":
                    overlay_mask = m
                else:
                    dil = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
                    ero = 1.0 - F.max_pool2d(1.0 - m, kernel_size=3, stride=1, padding=1)
                    overlay_mask = (dil - ero).clamp(0.0, 1.0)

                overlay_mask = overlay_mask.expand(raster_imgs.shape[0], 1, self.im_size, self.im_size)
                overlay_mask_3 = overlay_mask.repeat(1, 3, 1, 1)
                # 直接黑色填充，不使用alpha透明度
                overlay_imgs = raster_imgs * (1.0 - overlay_mask_3) + color_t * overlay_mask_3
                overlay_imgs = overlay_imgs.clamp(0.0, 1.0)

                save_mode = str(fullmask_vis_cfg.get("save_mode", "sidecar"))
                suffix = str(fullmask_vis_cfg.get("suffix", "_fullmask"))
                if save_mode == "replace":
                    out_fp = all_fp
                else:
                    out_fp = self.result_path / f'all_particles{suffix}.png'
                torchvision.utils.save_image(overlay_imgs, fp=out_fp)
            except Exception as e:
                self.print(f"[stroke_select.display] 叠加fullmask到all_particles失败: {e}")

        if self.make_video:
            from subprocess import call
            call([
                "ffmpeg",
                "-framerate", f"{self.args.framerate}",
                "-i", (self.frame_log_dir / "iter%d.png").as_posix(),
                "-vb", "20M",
                (self.result_path / "svgdreamer_rendering.mp4").as_posix()
            ])

    def load_renderer(self, path_svg=None):
        # 获取is_closed参数，如果配置中没有则为None（自动根据style决定）
        is_closed = getattr(self.x_cfg, 'is_closed', None)
        renderer = Painter(self.args.diffvg,
                           self.style,
                           self.x_cfg.num_segments,
                           self.x_cfg.segment_init,
                           self.x_cfg.radius,
                           self.im_size,
                           self.x_cfg.grid,
                           self.x_cfg.trainable_bg,
                           self.x_cfg.width,
                           path_svg=path_svg,
                           device=self.device,
                           is_closed=is_closed)
        return renderer

    def target_file_preprocess(self, tar_path: AnyPath):
        process_comp = transforms.Compose([
            transforms.Resize(size=(self.im_size, self.im_size)),
            transforms.ToTensor(),
            transforms.Lambda(lambda t: t.unsqueeze(0)),
        ])

        tar_pil = Image.open(tar_path).convert("RGB")  # open file
        target_img = process_comp(tar_pil)  # preprocess
        target_img = target_img.to(self.device)
        return target_img

    def extract_object(self,
                       iter: Union[str, int],
                       select_img: torch.Tensor,
                       fg_attn_map: np.ndarray,
                       bg_attn_map: np.ndarray,
                       tau: float = 0.2):
        # attention to mask
        bool_fg_attn_map = fg_attn_map > tau
        fg_mask = bool_fg_attn_map.astype(int)  # [w, h]

        def shrink_mask_contour(mask, epsilon_factor=0.1, erosion_kernel_size=36, dilation_kernel_size=3):
            mask = mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                epsilon = epsilon_factor * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                cv2.drawContours(mask, [approx], 0, 255, -1)
            kernel_erode = np.ones((erosion_kernel_size, erosion_kernel_size), np.uint8)
            mask = cv2.erode(mask, kernel_erode, iterations=1)
            kernel_dilate = np.ones((dilation_kernel_size, dilation_kernel_size), np.uint8)
            mask = cv2.dilate(mask, kernel_dilate, iterations=1)
            mask = (mask / 255).astype(np.uint8)
            return mask

        fg_mask = shrink_mask_contour(fg_mask)
        bg_mask = 1 - fg_mask

        select_img_np = select_img.cpu().numpy()
        fg_img = fg_mask * select_img_np
        fg_mask_ = np.expand_dims(np.array([fg_mask, fg_mask, fg_mask]), axis=0)
        fg_img[fg_mask_ == 0] = 1
        fg_img = (fg_img / fg_img.max() * 255)
        save_image(fg_img[0], self.mask_dir / f'{iter}_mask_fg.png')

        bg_img = bg_mask * select_img_np
        bg_mask_ = np.expand_dims(np.array([bg_mask, bg_mask, bg_mask]), axis=0)
        bg_img[bg_mask_ == 0] = 1
        bg_img = (bg_img / bg_img.max() * 255)
        save_image(bg_img[0], self.mask_dir / f'{iter}_mask_bg.png')

        fg_img_final = self.target_file_preprocess(self.mask_dir / f'{iter}_mask_fg.png')
        bg_img_final = self.target_file_preprocess(self.mask_dir / f'{iter}_mask_bg.png')

        fg_mask = fg_mask_[0][0, :, :]
        bg_mask = 1 - fg_mask
        return fg_img_final, bg_img_final, fg_mask, bg_mask

    def extract_ldm_attn(self,
                         iter: int,
                         model_cfg: omegaconf.DictConfig,
                         pipeline: DiffusionPipeline,
                         prompts: str,
                         gen_sample_path: AnyPath,
                         attn_init_cfg: omegaconf.DictConfig,
                         image_size: int,
                         token_ind: int,
                         attn_init: bool = True):
        if token_ind <= 0:
            raise ValueError("The 'token_ind' should be greater than 0")

        controller = AttentionStore() if attn_init else EmptyControl()

        height = width = model2res(model_cfg.model_id)
        outputs = pipeline.sample(prompt=[prompts],
                                  height=height,
                                  width=width,
                                  num_inference_steps=model_cfg.num_inference_steps,
                                  controller=controller,
                                  guidance_scale=model_cfg.guidance_scale,
                                  negative_prompt=self.args.neg_prompt,
                                  generator=self.g_device)
        outputs_np = [np.array(img) for img in outputs.images]
        view_images(outputs_np, save_image=True, fp=gen_sample_path)

        if attn_init:
            self.print(f"\nLDM attn-map logging:")

            cross_attention_maps, tokens = \
                pipeline.get_cross_attention([prompts],
                                             controller,
                                             res=attn_init_cfg.cross_attn_res,
                                             from_where=("up", "down"),
                                             save_path=self.sive_attn_dir / f"cross-attn-{iter}.png")

            self.print(f"the length of tokens is {len(tokens)}, select {token_ind}-th token")
            self.print(f"origin cross_attn_map shape: {cross_attention_maps.shape}")
            cross_attn_map = cross_attention_maps[:, :, token_ind]
            self.print(f"select cross_attn_map shape: {cross_attn_map.shape}")
            cross_attn_map = 255 * cross_attn_map / cross_attn_map.max()
            cross_attn_map = cross_attn_map.unsqueeze(-1).expand(*cross_attn_map.shape, 3)
            cross_attn_map = cross_attn_map.permute(2, 0, 1).unsqueeze(0)
            cross_attn_map = F.interpolate(cross_attn_map, size=image_size, mode='bicubic')
            cross_attn_map = torch.clamp(cross_attn_map, min=0, max=255)
            cross_attn_map = rgb2gray(cross_attn_map.squeeze(0).permute(1, 2, 0)).astype(np.float32)
            if cross_attn_map.shape[-1] != image_size and cross_attn_map.shape[-2] != image_size:
                cross_attn_map = cross_attn_map.reshape(image_size, image_size)
            cross_attn_map = (cross_attn_map - cross_attn_map.min()) / (cross_attn_map.max() - cross_attn_map.min())

            self_attention_maps, svd, vh_ = \
                pipeline.get_self_attention_comp(iter,
                                                 [prompts],
                                                 controller,
                                                 res=attn_init_cfg.self_attn_res,
                                                 from_where=("up", "down"),
                                                 img_size=image_size,
                                                 max_com=attn_init_cfg.max_com,
                                                 save_path=self.sive_attn_dir)

            if attn_init_cfg.mean_comp:
                self_attn = np.mean(vh_, axis=0)
                self.print(f"use the mean of {attn_init_cfg.max_com} comps.")
            else:
                self_attn = vh_[attn_init_cfg.comp_idx]
                self.print(f"select {attn_init_cfg.comp_idx}-th comp.")
            self_attn = (self_attn - self_attn.min()) / (self_attn.max() - self_attn.min())
            self_attn_vis = np.copy(self_attn)
            self_attn_vis = self_attn_vis * 255
            self_attn_vis = np.repeat(np.expand_dims(self_attn_vis, axis=2), 3, axis=2).astype(np.uint8)
            view_images(self_attn_vis, save_image=True, fp=self.sive_attn_dir / f"self-attn-final-{iter}.png")

            attn_map = attn_init_cfg.attn_coeff * cross_attn_map + (1 - attn_init_cfg.attn_coeff) * self_attn
            attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min())
            attn_map_vis = np.copy(attn_map)
            attn_map_vis = attn_map_vis * 255
            attn_map_vis = np.repeat(np.expand_dims(attn_map_vis, axis=2), 3, axis=2).astype(np.uint8)
            view_images(attn_map_vis, save_image=True, fp=self.sive_attn_dir / f'fusion-attn-{iter}.png')

            inverse_attn = 1 - attn_map
            reversed_attn_map_vis = np.copy(inverse_attn)
            reversed_attn_map_vis = reversed_attn_map_vis * 255
            reversed_attn_map_vis = np.repeat(np.expand_dims(reversed_attn_map_vis, axis=2), 3, axis=2).astype(np.uint8)
            view_images(reversed_attn_map_vis, save_image=True,
                        fp=self.sive_attn_dir / f'reversed-fusion-attn-{iter}.png')

            self.print(f"-> fusion attn_map: {attn_map.shape} \n")
        else:
            attn_map = None
            inverse_attn = None

        return attn_map, inverse_attn, controller

    def get_path_schedule(self,
                          path_schedule: str,
                          schedule_each: Union[int, List],
                          num_paths: int = None):
        if path_schedule == 'repeat':
            assert num_paths is not None
            return int(num_paths / schedule_each) * [schedule_each]
        elif path_schedule == 'list':
            assert isinstance(schedule_each, list) or isinstance(schedule_each, omegaconf.ListConfig)
            return schedule_each
        else:
            raise NotImplementedError
