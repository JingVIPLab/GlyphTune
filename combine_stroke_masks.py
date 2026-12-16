#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将 stroke_splitter.py 导出的笔画mask合成为一张mask，便于在 SVGDreamer 中做“选笔画生成”。

核心目标：
- 用户选择某些笔画（例如“羊”的羊角对应的笔画序号）
- 合成后的mask仅包含这些笔画区域
- 后续在 SVGDreamer 中设置：
    x.mask_init.use=True
    x.mask_init.mask_path=<合成mask路径>
  即可让初始点只在选中笔画区域内采样

mask约定：
- 黑色(0) = 形状区域（可采样/可生成）
- 白色(255) = 背景（不可采样/不可生成）

用法示例：
    # 1) 先做笔画拆分（会生成 *_indexed_preview.png 方便选笔画）
    python stroke_splitter.py --char "门" --output ./masks/men_strokes
    # 2) 打开 ./masks/yang_strokes/羊_indexed_preview.png 查看笔画编号
    # 3) 合成“羊角”笔画mask（假设是 1,2）
    python combine_stroke_masks.py --strokes-dir ./masks/yang_strokes --strokes 1,2 --output ./masks/yang_horn.png
"""

import argparse
import json
import os
import re
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


def _parse_strokes_arg(strokes: str) -> List[int]:
    """
    支持:
    - "1,2,3"
    - "1 2 3"
    - "1-3,6"
    """
    s = strokes.strip()
    if not s:
        return []

    parts = re.split(r"[,\s]+", s)
    out: List[int] = []
    for p in parts:
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            a_i, b_i = int(a), int(b)
            if a_i <= 0 or b_i <= 0:
                raise ValueError("笔画序号必须是正整数(1-based)")
            lo, hi = (a_i, b_i) if a_i <= b_i else (b_i, a_i)
            out.extend(list(range(lo, hi + 1)))
        else:
            i = int(p)
            if i <= 0:
                raise ValueError("笔画序号必须是正整数(1-based)")
            out.append(i)
    # 去重并保持排序
    return sorted(set(out))


def _load_mask(path: str, canvas_size: Optional[int] = None) -> np.ndarray:
    img = Image.open(path).convert("L")
    if canvas_size is not None and img.size != (canvas_size, canvas_size):
        img = img.resize((canvas_size, canvas_size), Image.LANCZOS)
    return np.array(img, dtype=np.uint8)


def _find_region_info(strokes_dir: str) -> Optional[str]:
    cand = os.path.join(strokes_dir, "region_info.json")
    return cand if os.path.exists(cand) else None


def _mask_paths_from_region_info(region_info_path: str, strokes_dir: str, stroke_indices: List[int]) -> List[str]:
    with open(region_info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    paths = []
    for idx in stroke_indices:
        key = f"stroke_{idx}"
        if key not in info:
            raise ValueError(f"region_info.json 中找不到 {key}，请检查笔画序号或重新生成。")
        rel = info[key].get("mask_path")
        if not rel:
            raise ValueError(f"{key} 缺少 mask_path")

        # mask_path 里可能是 "./masks/<dir>/region_stroke_x.png" 这类相对路径
        # 这里优先按 strokes_dir 直接拼文件名，避免工作目录影响
        fname = os.path.basename(rel)
        abs_path = os.path.join(strokes_dir, fname)
        if not os.path.exists(abs_path):
            # 再尝试按 rel 相对当前工作目录解析
            abs_path = os.path.abspath(rel)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"找不到笔画mask文件: {abs_path}")
        paths.append(abs_path)
    return paths


def _mask_paths_from_dir(strokes_dir: str, stroke_indices: List[int]) -> List[str]:
    paths = []
    for idx in stroke_indices:
        fname = f"region_stroke_{idx}.png"
        abs_path = os.path.join(strokes_dir, fname)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"找不到笔画mask文件: {abs_path}")
        paths.append(abs_path)
    return paths


def combine_masks(mask_paths: List[str], canvas_size: Optional[int] = None) -> np.ndarray:
    """
    合并策略：
    - 输入mask通常是 白底黑字（0=笔画,255=背景）
    - 取 pixel-wise minimum 即可得到笔画的“并集”
    """
    if len(mask_paths) == 0:
        raise ValueError("没有任何mask可合成")

    base = _load_mask(mask_paths[0], canvas_size=canvas_size)
    out = base.copy()
    for p in mask_paths[1:]:
        m = _load_mask(p, canvas_size=canvas_size)
        if m.shape != out.shape:
            raise ValueError(f"mask尺寸不一致: {p} {m.shape} vs {out.shape}")
        out = np.minimum(out, m)

    # 强制二值化到 {0,255}，避免由于插值导致的灰度
    out = np.where(out < 128, 0, 255).astype(np.uint8)
    return out


def main():
    parser = argparse.ArgumentParser(description="合成选定笔画的mask（用于选笔画生成）")
    parser.add_argument("--strokes-dir", type=str, required=True, help="stroke_splitter 输出目录（包含 region_stroke_*.png 与 region_info.json）")
    parser.add_argument("--strokes", type=str, required=True, help="要选择的笔画序号(1-based)，如 '1,2' 或 '1-3,6'")
    parser.add_argument("--output", type=str, required=True, help="输出mask路径（png）")
    parser.add_argument("--canvas-size", type=int, default=None, help="可选：强制resize到指定画布尺寸（默认不resize）")
    parser.add_argument("--invert", action="store_true", help="输出时反转mask（默认黑=形状，白=背景）")
    args = parser.parse_args()

    strokes_dir = args.strokes_dir
    if not os.path.isdir(strokes_dir):
        raise FileNotFoundError(f"strokes-dir 不是目录: {strokes_dir}")

    stroke_indices = _parse_strokes_arg(args.strokes)
    if len(stroke_indices) == 0:
        raise ValueError("strokes 为空")

    region_info_path = _find_region_info(strokes_dir)
    if region_info_path:
        mask_paths = _mask_paths_from_region_info(region_info_path, strokes_dir, stroke_indices)
    else:
        mask_paths = _mask_paths_from_dir(strokes_dir, stroke_indices)

    combined = combine_masks(mask_paths, canvas_size=args.canvas_size)
    if args.invert:
        combined = 255 - combined

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    Image.fromarray(combined).save(args.output)

    uniq = np.unique(combined)
    print(f"✓ 已合成mask: {args.output}")
    print(f"  strokes_dir: {strokes_dir}")
    print(f"  strokes: {stroke_indices}")
    print(f"  source_masks: {len(mask_paths)}")
    print(f"  unique_values: {uniq.tolist()}")


if __name__ == "__main__":
    main()


