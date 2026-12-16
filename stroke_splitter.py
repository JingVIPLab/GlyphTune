#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
中文汉字笔画拆分工具
基于 Make Me a Hanzi 数据

用法:
    # 拆分单个汉字
    python stroke_splitter.py --char "共" --output ./masks/gong_strokes
    
    # 拆分多个汉字
    python stroke_splitter.py --char "刀剑" --output ./masks/dao_jian_strokes
    
    # 自定义笔画粗细
    python stroke_splitter.py --char "龙" --output ./masks/long_strokes --stroke-width 60
    
    # 查看汉字笔画数
    python stroke_splitter.py --char "刀" --info
"""

import json
import os
import argparse
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple, Optional
import re


class ChineseStrokeSplitter:
    """中文笔画拆分器"""
    
    def __init__(self, hanzi_data_path: str = None):
        """
        Args:
            hanzi_data_path: Make Me a Hanzi 的 graphics.txt 路径
        """
        if hanzi_data_path is None:
            # 默认路径
            script_dir = os.path.dirname(os.path.abspath(__file__))
            hanzi_data_path = os.path.join(script_dir, "makemeahanzi", "graphics.txt")
        
        self.hanzi_data = {}
        self.hanzi_data_path = hanzi_data_path
        self._load_hanzi_data(hanzi_data_path)
    
    def _load_hanzi_data(self, path: str):
        """加载汉字笔画数据"""
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"找不到汉字数据文件: {path}\n"
                "请先下载: git clone https://github.com/skishore/makemeahanzi.git"
            )
        
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    char = data['character']
                    self.hanzi_data[char] = data
                except json.JSONDecodeError:
                    continue
        
        print(f"✓ 已加载 {len(self.hanzi_data)} 个汉字的笔画数据")
    
    def get_character_info(self, character: str) -> dict:
        """
        获取汉字的信息
        
        Args:
            character: 单个汉字
            
        Returns:
            dict: 汉字信息
        """
        if character not in self.hanzi_data:
            raise ValueError(f"找不到汉字 '{character}' 的笔画数据")
        
        data = self.hanzi_data[character]
        return {
            "character": character,
            "stroke_count": len(data.get('strokes', [])),
            "medians": data.get('medians', [])  # 笔画中线，用于确定笔顺
        }
    
    def get_strokes(self, character: str) -> List[str]:
        """
        获取汉字的所有笔画 SVG 路径
        
        Args:
            character: 单个汉字
            
        Returns:
            list of SVG path strings
        """
        if character not in self.hanzi_data:
            raise ValueError(f"找不到汉字 '{character}' 的笔画数据")
        
        return self.hanzi_data[character].get('strokes', [])
    
    def _parse_svg_path(self, path_str: str) -> List[Tuple[str, List[float]]]:
        """
        解析 SVG path 字符串
        
        Args:
            path_str: SVG path 字符串，如 "M 503 633 Q 559 557 ..."
            
        Returns:
            List of (command, params) tuples
        """
        commands = []
        # 匹配 SVG path 命令
        pattern = r'([MLHVCSQTAZ])([^MLHVCSQTAZ]*)'
        matches = re.findall(pattern, path_str.upper())
        
        for cmd, params_str in matches:
            params = []
            if params_str.strip():
                # 解析数字参数
                nums = re.findall(r'-?\d+\.?\d*', params_str)
                params = [float(n) for n in nums]
            commands.append((cmd, params))
        
        return commands
    
    def _render_path_to_mask(self,
                             path_str: str,
                             canvas_size: int = 600,
                             stroke_width: int = 50,
                             fill: bool = True) -> np.ndarray:
        """
        将 SVG path 渲染为 mask 图像
        
        Make Me a Hanzi 使用 1024x1024 坐标系，Y 轴需要翻转
        
        Args:
            path_str: SVG path 字符串
            canvas_size: 输出图像尺寸
            stroke_width: 笔画宽度
            fill: 是否填充
            
        Returns:
            numpy array (H, W), 值为 0 或 255
        """
        try:
            import cairosvg
            from io import BytesIO
            
            # 计算缩放和偏移，使汉字居中
            # Make Me a Hanzi 坐标范围大约是 0-1024，但实际内容在 0-900 左右
            # Y 轴是向上的，需要翻转
            
            # 白底黑字：白色背景，黑色笔画（与项目其他mask保持一致）
            svg_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" 
     width="{canvas_size}" height="{canvas_size}" 
     viewBox="0 0 1024 1024">
    <rect width="1024" height="1024" fill="white"/>
    <g transform="scale(1, -1) translate(0, -900)">
        <path d="{path_str}" 
              fill="{"black" if fill else "none"}" 
              stroke="black" 
              stroke-width="{stroke_width}"
              stroke-linecap="round"
              stroke-linejoin="round"/>
    </g>
</svg>'''
            
            # 转换为 PNG
            png_data = cairosvg.svg2png(
                bytestring=svg_content.encode('utf-8'),
                output_width=canvas_size,
                output_height=canvas_size
            )
            
            # 读取为 numpy 数组
            img = Image.open(BytesIO(png_data)).convert('L')
            mask = np.array(img)
            
            # 二值化：白底黑字，黑色(值小)是笔画区域
            # 保持原样返回，不做反转
            # mask值: 0=黑色(笔画), 255=白色(背景)
            mask = np.where(mask < 200, 0, 255).astype(np.uint8)
            
            return mask
            
        except ImportError:
            print("警告: 未安装 cairosvg，尝试使用 PIL 绘制（效果可能较差）")
            return self._render_path_to_mask_pil(path_str, canvas_size, stroke_width)
    
    def _render_path_to_mask_pil(self,
                                  path_str: str,
                                  canvas_size: int = 600,
                                  stroke_width: int = 50) -> np.ndarray:
        """
        使用 PIL 渲染 SVG path（备用方法，效果较差）
        白底黑字：255=白色背景，0=黑色笔画
        """
        from PIL import Image, ImageDraw
        
        img = Image.new('L', (canvas_size, canvas_size), 255)  # 白色背景
        draw = ImageDraw.Draw(img)
        
        commands = self._parse_svg_path(path_str)
        
        scale = canvas_size / 1024
        points = []
        current_x, current_y = 0, 0
        
        for cmd, params in commands:
            if cmd == 'M':
                current_x, current_y = params[0], params[1]
                points.append((
                    current_x * scale,
                    (900 - current_y) * scale  # Y 轴翻转
                ))
            elif cmd == 'L':
                current_x, current_y = params[0], params[1]
                points.append((
                    current_x * scale,
                    (900 - current_y) * scale
                ))
            elif cmd == 'Q':  # 二次贝塞尔曲线
                # 简化处理：只取端点
                if len(params) >= 4:
                    current_x, current_y = params[2], params[3]
                    points.append((
                        current_x * scale,
                        (900 - current_y) * scale
                    ))
            elif cmd == 'C':  # 三次贝塞尔曲线
                if len(params) >= 6:
                    current_x, current_y = params[4], params[5]
                    points.append((
                        current_x * scale,
                        (900 - current_y) * scale
                    ))
            elif cmd == 'Z':
                if points:
                    points.append(points[0])  # 闭合路径
        
        if len(points) >= 2:
            # 绘制线条（黑色=0）
            draw.line(points, fill=0, width=int(stroke_width * scale))
            # 填充多边形（黑色=0）
            if len(points) >= 3:
                draw.polygon(points, fill=0)
        
        return np.array(img)
    
    def split_character(self,
                        character: str,
                        output_dir: str,
                        canvas_size: int = 600,
                        stroke_width: int = 50,
                        padding: int = 20) -> Dict:
        """
        拆分汉字为多个笔画 mask
        
        Args:
            character: 要拆分的汉字
            output_dir: 输出目录
            canvas_size: 图像尺寸
            stroke_width: 笔画宽度
            padding: 边距
            
        Returns:
            dict: 区域信息，与现有的 region_info.json 格式兼容
        """
        os.makedirs(output_dir, exist_ok=True)
        
        strokes = self.get_strokes(character)
        # 获取笔画中心线数据（medians）
        medians = self.hanzi_data[character].get('medians', [])
        print(f"\n汉字 '{character}' 共有 {len(strokes)} 笔")
        
        region_info = {}
        all_masks = []
        
        for i, stroke_path in enumerate(strokes):
            stroke_name = f"stroke_{i+1}"
            
            # 生成 mask
            mask = self._render_path_to_mask(stroke_path, canvas_size, stroke_width)
            all_masks.append(mask)
            
            # 保存 mask
            mask_filename = f"region_{stroke_name}.png"
            mask_path = os.path.join(output_dir, mask_filename)
            Image.fromarray(mask).save(mask_path)
            
            # 计算边界框和中心（黑色=0是笔画区域）
            ys, xs = np.where(mask == 0)
            if len(xs) > 0:
                bbox = {
                    "x_min": int(xs.min()),
                    "y_min": int(ys.min()),
                    "x_max": int(xs.max()),
                    "y_max": int(ys.max())
                }
                center = {
                    "x": float(xs.mean()),
                    "y": float(ys.mean())
                }
                area = int(np.sum(mask == 0))  # 黑色像素数量
            else:
                bbox = {"x_min": 0, "y_min": 0, "x_max": 0, "y_max": 0}
                center = {"x": canvas_size // 2, "y": canvas_size // 2}
                area = 0
            
            # 转换 medians 坐标到 canvas 空间
            # Make Me a Hanzi 使用 1024x1024 坐标系，Y轴向上
            # 需要转换到 canvas_size，Y轴向下
            median_coords_canvas = []
            if i < len(medians) and medians[i]:
                scale = canvas_size / 1024.0
                for point in medians[i]:
                    x_canvas = point[0] * scale
                    y_canvas = (900 - point[1]) * scale  # Y轴翻转，与渲染逻辑一致
                    median_coords_canvas.append([float(x_canvas), float(y_canvas)])
            
            region_info[stroke_name] = {
                "mask_path": f"./masks/{os.path.basename(output_dir)}/{mask_filename}",
                "bbox": bbox,
                "center": center,
                "area": area,
                "stroke_index": i + 1,
                "stroke_order": i + 1,  # 笔顺
                "medians": median_coords_canvas  # 笔画中心线坐标（骨架）
            }
            
            print(f"  笔画 {i+1}: area={area:,}, center=({center['x']:.0f}, {center['y']:.0f})")
        
        # 保存区域信息
        info_path = os.path.join(output_dir, "region_info.json")
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(region_info, f, ensure_ascii=False, indent=2)
        print(f"\n✓ 区域信息已保存到: {info_path}")
        
        # 生成完整汉字的 mask（合并所有笔画）
        # 白底黑字：白色=255，黑色=0，用 minimum 合并
        full_mask = np.full((canvas_size, canvas_size), 255, dtype=np.uint8)
        for m in all_masks:
            full_mask = np.minimum(full_mask, m)
        
        full_path = os.path.join(output_dir, f"{character}_full.png")
        Image.fromarray(full_mask).save(full_path)
        print(f"✓ 完整汉字 mask: {full_path}")
        
        # 生成预览图（所有笔画用不同颜色）
        self._generate_preview(all_masks, character, output_dir, canvas_size)
        
        return region_info
    
    def _generate_preview(self,
                          masks: List[np.ndarray],
                          character: str,
                          output_dir: str,
                          canvas_size: int):
        """生成笔画预览图，每个笔画用不同颜色，并额外输出带笔画编号的预览图。"""
        # 定义颜色列表
        colors = [
            (255, 0, 0),      # 红
            (0, 255, 0),      # 绿
            (0, 0, 255),      # 蓝
            (255, 255, 0),    # 黄
            (255, 0, 255),    # 品红
            (0, 255, 255),    # 青
            (255, 128, 0),    # 橙
            (128, 0, 255),    # 紫
            (0, 255, 128),    # 青绿
            (255, 0, 128),    # 粉红
            (128, 255, 0),    # 黄绿
            (0, 128, 255),    # 天蓝
        ]
        
        # 白色背景
        preview = np.full((canvas_size, canvas_size, 3), 255, dtype=np.uint8)
        
        for i, mask in enumerate(masks):
            color = colors[i % len(colors)]
            for c in range(3):
                # mask == 0 表示笔画区域（黑色）
                preview[:, :, c] = np.where(
                    mask == 0,
                    color[c],
                    preview[:, :, c]
                )
        
        preview_path = os.path.join(output_dir, f"{character}_preview.png")
        Image.fromarray(preview).save(preview_path)
        print(f"✓ 笔画预览图: {preview_path}")

        # 生成带编号的预览图，方便用户选择笔画（1-based）
        try:
            from PIL import ImageDraw, ImageFont

            indexed = Image.fromarray(preview.copy())
            draw = ImageDraw.Draw(indexed)

            # 尝试加载更清晰的字体；失败则回退默认字体
            font = None
            for fp in [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            ]:
                try:
                    if os.path.exists(fp):
                        font = ImageFont.truetype(fp, size=max(14, canvas_size // 35))
                        break
                except Exception:
                    continue
            if font is None:
                font = ImageFont.load_default()

            for i, mask in enumerate(masks):
                ys, xs = np.where(mask == 0)
                if len(xs) == 0:
                    continue
                cx = float(xs.mean())
                cy = float(ys.mean())
                label = str(i + 1)

                # 画一个白底黑边的小圆角框，提升可读性
                bbox = draw.textbbox((cx, cy), label, font=font, anchor="mm")
                pad = 4
                x0, y0, x1, y1 = bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad
                draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=(255, 255, 255), outline=(0, 0, 0), width=2)
                draw.text((cx, cy), label, fill=(0, 0, 0), font=font, anchor="mm")

            indexed_path = os.path.join(output_dir, f"{character}_indexed_preview.png")
            indexed.save(indexed_path)
            print(f"✓ 带编号笔画预览图: {indexed_path}")
        except Exception as e:
            print(f"警告: 生成带编号预览图失败: {e}")
    
    def split_multiple_characters(self,
                                   characters: str,
                                   output_base_dir: str,
                                   canvas_size: int = 600,
                                   stroke_width: int = 50) -> Dict[str, Dict]:
        """
        拆分多个汉字
        
        Args:
            characters: 多个汉字组成的字符串
            output_base_dir: 输出基础目录
            
        Returns:
            dict: {character: region_info}
        """
        all_results = {}
        
        for char in characters:
            if char.strip():
                try:
                    output_dir = os.path.join(output_base_dir, f"{char}_strokes")
                    result = self.split_character(
                        char, output_dir, canvas_size, stroke_width
                    )
                    all_results[char] = result
                except ValueError as e:
                    print(f"警告: {e}")
        
        return all_results
    
    def list_supported_characters(self, start: int = 0, count: int = 100) -> List[str]:
        """列出支持的汉字（用于调试）"""
        chars = list(self.hanzi_data.keys())
        return chars[start:start + count]


def main():
    parser = argparse.ArgumentParser(
        description='中文汉字笔画拆分工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 拆分 "刀" 字
    python stroke_splitter.py --char "刀" --output ./masks/dao_strokes
    
    # 拆分 "刀" 字并自定义笔画粗细
    python stroke_splitter.py --char "刀" --output ./masks/dao_strokes --stroke-width 60
    
    # 只查看汉字信息
    python stroke_splitter.py --char "龙" --info
    
    # 拆分多个汉字
    python stroke_splitter.py --char "刀剑" --output ./masks/multi_chars
        """
    )
    parser.add_argument('--char', type=str, required=True, 
                        help='要拆分的汉字（可以是多个）')
    parser.add_argument('--output', type=str, default='./masks/strokes',
                        help='输出目录 (默认: ./masks/strokes)')
    parser.add_argument('--canvas-size', type=int, default=600,
                        help='画布大小 (默认: 600)')
    parser.add_argument('--stroke-width', type=int, default=50,
                        help='笔画宽度 (默认: 50)')
    parser.add_argument('--data-path', type=str, default=None,
                        help='graphics.txt 路径 (默认: ./makemeahanzi/graphics.txt)')
    parser.add_argument('--info', action='store_true',
                        help='只显示汉字信息，不生成 mask')
    
    args = parser.parse_args()
    
    # 初始化拆分器
    splitter = ChineseStrokeSplitter(args.data_path)
    
    if args.info:
        # 只显示信息
        for char in args.char:
            if char.strip():
                try:
                    info = splitter.get_character_info(char)
                    print(f"\n汉字: {info['character']}")
                    print(f"笔画数: {info['stroke_count']}")
                except ValueError as e:
                    print(f"错误: {e}")
    else:
        # 执行拆分
        if len(args.char) == 1:
            splitter.split_character(
                character=args.char,
                output_dir=args.output,
                canvas_size=args.canvas_size,
                stroke_width=args.stroke_width
            )
        else:
            splitter.split_multiple_characters(
                characters=args.char,
                output_base_dir=args.output,
                canvas_size=args.canvas_size,
                stroke_width=args.stroke_width
            )
    
    print("\n完成!")


if __name__ == "__main__":
    main()

