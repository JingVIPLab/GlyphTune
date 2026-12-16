# -*- coding: utf-8 -*-
# Author: ximing xing
# Description: the main func of this project.
# Copyright (c) 2023, XiMing Xing.


import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
print("[svgdreamer] CUDA_VISIBLE_DEVICES=%s" % os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)

_mem_frac=os.environ.get("CUDA_MEM_FRACTION")
if _mem_frac:
    import torch
    torch.cuda.set_per_process_memory_fraction(float(_mem_frac), device=0)
    print("[svgdreamer] CUDA_MEM_FRACTION=%s" % _mem_frac, flush=True)
import sys
from functools import partial
from pathlib import Path

from accelerate.utils import set_seed
import hydra
import omegaconf
from omegaconf import OmegaConf

from svgdreamer.utils.scene_expander import expand_prompt

sys.path.append(os.path.split(os.path.abspath(os.path.dirname(__file__)))[0])

from svgdreamer.utils import render_batch_wrap, get_seed_range
from svgdreamer.pipelines.SVGDreamer_pipeline import SVGDreamerPipeline


def _exp_name_from_strokes_dir(strokes_dir: str, fallback: str = "unnamed") -> str:
    if strokes_dir is None:
        return fallback
    text = str(strokes_dir).strip()
    if text in ("", "~", "None"):
        return fallback

    name = Path(text).name
    if name.endswith("_strokes"):
        name = name[:-len("_strokes")]
    return name or fallback


OmegaConf.register_new_resolver("exp_from_strokes_dir", _exp_name_from_strokes_dir, replace=True)


# 内置情感词典：情感标签 -> 注入 phi 的英文氛围短语（保证消融实验的可复现性）
# 只描述"氛围/色调/情绪"，不描述具体物体，避免与内容 prompt(y_c) 抢语义。
EMOTION_AFFECT_PRESETS = {
    "快乐": "a joyful cheerful happy atmosphere, warm bright saturated colors, uplifting and energetic mood",
    "孤独": "a lonely solitary melancholic atmosphere, cold desaturated blue tones, quiet empty and isolated mood",
    "悲伤": "a sad sorrowful gloomy atmosphere, muted grey-blue desaturated tones, heavy drooping and downcast mood",
    "紧张": "a tense anxious uneasy atmosphere, harsh high-contrast colors, sharp unstable and dramatic mood",
    "宁静": "a calm peaceful serene atmosphere, soft gentle pastel tones, relaxed and tranquil mood",
    "恐怖": "an ominous eerie frightening atmosphere, dark gloomy low-key colors, menacing and threatening mood",
}


def resolve_affect_prompt(emotion_cfg) -> str:
    """解析注入 phi 的情感氛围 prompt。

    优先级：手填 emotion.affect_prompt > 内置词典 EMOTION_AFFECT_PRESETS[emotion.label]。
    返回空字符串表示未指定（调用方据此回退到内容 prompt，即等价 baseline）。
    """
    manual = (emotion_cfg.get("affect_prompt") or "").strip() if emotion_cfg else ""
    if manual:
        return manual

    label = (emotion_cfg.get("label") or "").strip() if emotion_cfg else ""
    if not label:
        return ""

    preset = EMOTION_AFFECT_PRESETS.get(label)
    if preset:
        return preset

    # 词典里没有的标签：直接把标签本身作为弱氛围提示，避免静默失败。
    print(f"[Emotion] 警告：情感标签 '{label}' 不在内置词典中，将直接作为 affect_prompt 使用。"
          f" 可用标签: {list(EMOTION_AFFECT_PRESETS.keys())}")
    return label


@hydra.main(version_base=None, config_path="conf", config_name='config')
def main(cfg: omegaconf.DictConfig):
    """
    The project configuration is stored in './conf/config.yaml'
    And style configurations are stored in './conf/x/iconographic.yaml'
    """

    # set seed
    set_seed(cfg.seed)
    seed_range = get_seed_range(cfg.srange) if cfg.multirun else None

    # render function
    render_batch_fn = partial(render_batch_wrap, cfg=cfg, seed_range=seed_range)

    # 场景驱动 Prompt 扩展：支持仅输入 character + scene（无需手动 prompt）
    final_prompt = cfg.prompt
    emotion_cfg = cfg.get("emotion", {})
    direct_scene = (cfg.get("scene") or "").strip()
    direct_character = (cfg.get("character") or "").strip()
    use_scene_expander = emotion_cfg.get("use", False) or (direct_scene and direct_character)

    if use_scene_expander:
        # 兼容旧字段 emotion.type，并允许新语义字段 emotion.scene
        scene_keyword = (direct_scene or emotion_cfg.get("scene") or emotion_cfg.get("type") or "").strip()
        character = (direct_character or emotion_cfg.get("character") or "").strip()
        prompt_lang = (cfg.get("prompt_lang") or emotion_cfg.get("lang") or "auto").strip()

        if not character:
            # 兼容历史用法：未显式传 character 时回退到 prompt 本身。
            character = (cfg.prompt or "").strip()

        if not scene_keyword:
            raise ValueError("启用场景扩展时必须提供场景关键词：scene 或 emotion.scene（旧字段 emotion.type 也可）")
        if not character:
            raise ValueError("启用场景扩展时必须提供目标汉字：character 或 emotion.character（可不填 prompt）")

        final_prompt = expand_prompt(character, scene_keyword, output_lang=prompt_lang)
        if not final_prompt or not str(final_prompt).strip():
            # 极端兜底，确保下游始终拿到可用于笔画匹配的简短描述。
            final_prompt = scene_keyword

        print(f"[SceneExpander] ({prompt_lang}) {character} + {scene_keyword} -> {final_prompt}")

    if not final_prompt or not str(final_prompt).strip():
        raise ValueError("未获得有效 prompt。请提供 prompt，或提供 character + scene（或 emotion.character + emotion.scene）")

    # ===== phi 情感解耦：解析内容 prompt(y_c) 与情感 prompt(y_a) =====
    # 内容 prompt 可被 emotion.content_prompt 覆盖，否则沿用上面得到的 final_prompt
    manual_content = (emotion_cfg.get("content_prompt") or "").strip() if emotion_cfg else ""
    if manual_content:
        final_prompt = manual_content

    affect_phi = bool(emotion_cfg.get("affect_phi", False)) if emotion_cfg else False
    affect_prompt = resolve_affect_prompt(emotion_cfg) if affect_phi else ""

    # 把解析结果写回 cfg，供下游 pipeline(VPSD_stage) 读取，集中在入口完成解析
    if "emotion" not in cfg or cfg.emotion is None:
        cfg.emotion = {}
    cfg.emotion.affect_phi = affect_phi and bool(affect_prompt)
    cfg.emotion.affect_prompt = affect_prompt
    cfg.emotion.content_prompt = final_prompt

    if affect_phi and not affect_prompt:
        print("[Emotion] 已开启 affect_phi 但未解析到情感 prompt（缺少 label/affect_prompt），将回退为普通 baseline。")
    elif cfg.emotion.affect_phi:
        print(f"[Emotion] phi 情感解耦已启用 | 内容 y_c: {final_prompt} | 情感 y_a: {affect_prompt}")

    if not cfg.multirun:  # generate SVG multiple times
        pipe = SVGDreamerPipeline(cfg)
        pipe.painterly_rendering(final_prompt)
    else:  # generate many SVG at once
        render_batch_fn(pipeline=SVGDreamerPipeline, text_prompt=final_prompt, target_file=None)


if __name__ == '__main__':
    main()
