# -*- coding: utf-8 -*-
"""
SVG拓扑初始化模块

从 makemeahanzi 的 SVG 笔画路径直接解析出贝塞尔曲线控制点，
作为 pydiffvg 的路径初始化，替代随机圆形初始化。

核心思路：
  - makemeahanzi 每个笔画是一条闭合SVG路径（M/Q/C/L/Z命令）
  - 解析这些命令，将二次贝塞尔(Q)提升为三次贝塞尔(C)
  - 所有路径段统一为 cubic Bézier（与 pydiffvg num_control_points=[2]*N 兼容）
  - 应用坐标变换：makemeahanzi Y轴向上，1024x1024 → canvas坐标
"""

import re
import json
import os
import numpy as np
import torch
from typing import List, Tuple, Optional


def parse_svg_path(path_str: str) -> List[Tuple[str, List[float]]]:
    """解析SVG path字符串为 (command, params) 列表"""
    commands = []
    pattern = r'([MLHVCSQTAZmlhvcsqtaz])([^MLHVCSQTAZmlhvcsqtaz]*)'
    matches = re.findall(pattern, path_str)
    for cmd, params_str in matches:
        params = []
        if params_str.strip():
            nums = re.findall(r'-?\d+\.?\d*', params_str)
            params = [float(n) for n in nums]
        commands.append((cmd, params))
    return commands


def quadratic_to_cubic(p0, p1_q, p2):
    """将二次贝塞尔曲线 (p0, p1_q, p2) 转换为三次贝塞尔 (p0, cp1, cp2, p2)"""
    # cp1 = p0 + 2/3 * (p1_q - p0)
    # cp2 = p2 + 2/3 * (p1_q - p2)
    cp1 = (p0[0] + 2.0/3.0 * (p1_q[0] - p0[0]),
           p0[1] + 2.0/3.0 * (p1_q[1] - p0[1]))
    cp2 = (p2[0] + 2.0/3.0 * (p1_q[0] - p2[0]),
           p2[1] + 2.0/3.0 * (p1_q[1] - p2[1]))
    return cp1, cp2


def line_to_cubic(p0, p1):
    """将直线段 (p0, p1) 转换为三次贝塞尔 (p0, cp1, cp2, p1)"""
    # cp1 = p0 + 1/3*(p1 - p0), cp2 = p0 + 2/3*(p1 - p0)
    cp1 = (p0[0] + (p1[0] - p0[0]) / 3.0,
           p0[1] + (p1[1] - p0[1]) / 3.0)
    cp2 = (p0[0] + 2.0 * (p1[0] - p0[0]) / 3.0,
           p0[1] + 2.0 * (p1[1] - p0[1]) / 3.0)
    return cp1, cp2


def svg_path_to_cubic_segments(path_str: str) -> List[List[Tuple[float, float]]]:
    """
    将SVG路径解析为三次贝塞尔曲线段列表。
    
    每个segment是4个点: [p0, cp1, cp2, p3]
    
    Returns:
        segments: list of [(x,y), (x,y), (x,y), (x,y)]
    """
    commands = parse_svg_path(path_str)
    segments = []
    
    current = (0.0, 0.0)
    start = (0.0, 0.0)  # 子路径起始点（M命令设置）
    
    for cmd, params in commands:
        if cmd == 'M':
            # MoveTo: 消耗成对的坐标
            current = (params[0], params[1])
            start = current
            # M后面如果有额外坐标对，视为隐式L命令
            i = 2
            while i + 1 < len(params):
                p1 = (params[i], params[i+1])
                cp1, cp2 = line_to_cubic(current, p1)
                segments.append([current, cp1, cp2, p1])
                current = p1
                i += 2
        elif cmd == 'L':
            # LineTo
            i = 0
            while i + 1 < len(params):
                p1 = (params[i], params[i+1])
                cp1, cp2 = line_to_cubic(current, p1)
                segments.append([current, cp1, cp2, p1])
                current = p1
                i += 2
        elif cmd == 'Q':
            # Quadratic Bézier
            i = 0
            while i + 3 < len(params):
                p1_q = (params[i], params[i+1])
                p2 = (params[i+2], params[i+3])
                cp1, cp2 = quadratic_to_cubic(current, p1_q, p2)
                segments.append([current, cp1, cp2, p2])
                current = p2
                i += 4
        elif cmd == 'C':
            # Cubic Bézier
            i = 0
            while i + 5 < len(params):
                cp1 = (params[i], params[i+1])
                cp2 = (params[i+2], params[i+3])
                p3 = (params[i+4], params[i+5])
                segments.append([current, cp1, cp2, p3])
                current = p3
                i += 6
        elif cmd == 'Z' or cmd == 'z':
            # ClosePath: 如果当前点 != 起始点，添加一条线段
            if abs(current[0] - start[0]) > 1e-6 or abs(current[1] - start[1]) > 1e-6:
                cp1, cp2 = line_to_cubic(current, start)
                segments.append([current, cp1, cp2, start])
            current = start
        # 暂不处理其他命令(H/V/S/T/A)，makemeahanzi主要使用M/Q/C/L/Z
    
    return segments


def transform_point(x, y, canvas_size, source_size=1024, y_offset=900):
    """
    makemeahanzi坐标 → canvas坐标
    
    makemeahanzi: Y轴向上, 范围约0~1024, transform="scale(1,-1) translate(0,-900)"
    canvas: Y轴向下, 范围0~canvas_size
    """
    scale = canvas_size / source_size
    x_out = x * scale
    y_out = (y_offset - y) * scale
    return x_out, y_out


def svg_path_to_pydiffvg_points(path_str: str, canvas_size: int = 600,
                                 max_segments: int = None) -> Tuple[torch.LongTensor, torch.FloatTensor]:
    """
    将makemeahanzi SVG path → pydiffvg Path 所需的 (num_control_points, points)
    
    pydiffvg 闭合三次贝塞尔格式:
      num_control_points = [2] * num_segments
      points = [p0, cp1, cp2,  cp1', cp2', ...,  cpN_1, cpN_2]
      共 num_segments * 3 个点（闭合时最后一个segment的终点就是第一个点）
    
    Args:
        path_str: SVG path string
        canvas_size: 目标画布尺寸
        max_segments: 最大segment数。若为None则保留全部。
                      若实际segment数>max_segments，均匀采样
    
    Returns:
        num_control_points: LongTensor [num_segments]
        points: FloatTensor [num_segments*3, 2]
    """
    segments = svg_path_to_cubic_segments(path_str)
    
    if len(segments) == 0:
        # 退化情况：返回一个小圆
        return _fallback_circle(canvas_size)
    
    # 可选的segment采样
    if max_segments is not None and len(segments) > max_segments:
        indices = np.round(np.linspace(0, len(segments) - 1, max_segments)).astype(int)
        segments = [segments[i] for i in indices]
    
    num_segs = len(segments)
    
    # 构建points: 闭合曲线 → [p0, cp1_0, cp2_0, cp1_1, cp2_1, ..., cp1_{n-1}, cp2_{n-1}]
    # 即: 第一个segment贡献 p0,cp1,cp2; 后续segment只贡献 cp1,cp2 (因为p0是前一个的终点)
    # 但pydiffvg闭合曲线的points格式:
    #   对于N个segments, 共3N个点:
    #   seg0: points[0]=p0, points[1]=cp1, points[2]=cp2
    #   seg1: points[3]=p1, points[4]=cp1, points[5]=cp2
    #   ...
    #   segN-1: points[3*(N-1)]=p_{N-1}, ..
    #   闭合时 seg0 的起点 = points[0], segN-1 的终点隐式 = points[0]
    
    points = []
    for i, seg in enumerate(segments):
        p0, cp1, cp2, p3 = seg
        # 每个segment写入: anchor, ctrl1, ctrl2
        # anchor 即这个segment的起始点
        ax, ay = transform_point(p0[0], p0[1], canvas_size)
        c1x, c1y = transform_point(cp1[0], cp1[1], canvas_size)
        c2x, c2y = transform_point(cp2[0], cp2[1], canvas_size)
        points.append([ax, ay])
        points.append([c1x, c1y])
        points.append([c2x, c2y])
    
    num_control_points = torch.LongTensor([2] * num_segs)
    points_tensor = torch.FloatTensor(points)
    
    return num_control_points, points_tensor


def _fallback_circle(canvas_size, radius=20, center=None):
    """退化时生成小圆作为fallback"""
    num_segments = 4
    if center is None:
        center = (canvas_size / 2.0, canvas_size / 2.0)
    points = []
    avg_degree = 360 / (num_segments * 3)
    for i in range(num_segments * 3):
        px = center[0] + radius * np.cos(np.deg2rad(i * avg_degree))
        py = center[1] + radius * np.sin(np.deg2rad(i * avg_degree))
        points.append([px, py])
    return torch.LongTensor([2] * num_segments), torch.FloatTensor(points)


class TopologyCoordInit:
    """
    基于makemeahanzi SVG笔画路径的拓扑初始化器
    
    替代 MaskCoordInit/RandomCoordInit 等，直接为每个笔画提供真实的SVG拓扑。
    
    使用方式:
      1. 在 component_wise_path_init 中设置 init_type='topology'
      2. Painter.get_path() 中检测到 topology 模式时调用 get_topology_path() 
         直接返回完整的 pydiffvg.Path，跳过随机圆形初始化
    """
    
    def __init__(self, character: str, stroke_indices: List[int],
                 canvas_size: int = 600,
                 max_segments_per_stroke: int = None,
                 hanzi_data_path: str = None):
        """
        Args:
            character: 汉字字符
            stroke_indices: 要使用的笔画索引列表 (1-based)
            canvas_size: 画布尺寸
            max_segments_per_stroke: 每个笔画最大segment数，超过则均匀采样
            hanzi_data_path: graphics.txt路径
        """
        self.character = character
        self.stroke_indices = stroke_indices
        self.canvas_size = canvas_size
        self.max_segments = max_segments_per_stroke
        
        # 加载makemeahanzi数据
        if hanzi_data_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            hanzi_data_path = os.path.join(script_dir, "..", "..", "makemeahanzi", "graphics.txt")
        
        self.stroke_paths = []
        self._load_stroke_paths(hanzi_data_path, character, stroke_indices)
        
        self._current_idx = 0  # 当前分配到第几个笔画的path
    
    def _load_stroke_paths(self, data_path, character, stroke_indices):
        """加载指定汉字指定笔画的SVG路径"""
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"找不到makemeahanzi数据: {data_path}")
        
        char_data = None
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    d = json.loads(line.strip())
                    if d['character'] == character:
                        char_data = d
                        break
                except json.JSONDecodeError:
                    continue
        
        if char_data is None:
            raise ValueError(f"找不到汉字 '{character}' 的笔画数据")
        
        all_strokes = char_data.get('strokes', [])
        for idx in stroke_indices:
            if 1 <= idx <= len(all_strokes):
                self.stroke_paths.append(all_strokes[idx - 1])
            else:
                print(f"警告: 笔画索引 {idx} 超出范围(1-{len(all_strokes)})，将使用圆形fallback")
                self.stroke_paths.append(None)
    
    def get_topology_path(self):
        """
        获取下一个笔画的拓扑路径数据
        
        Returns:
            num_control_points: LongTensor
            points: FloatTensor [N, 2]
            center: (x, y) 路径中心，用于颜色采样
        """
        if self._current_idx >= len(self.stroke_paths):
            # 所有笔画用完，循环使用
            self._current_idx = 0
        
        path_str = self.stroke_paths[self._current_idx]
        self._current_idx += 1
        
        if path_str is None:
            ncp, pts = _fallback_circle(self.canvas_size)
            center = (self.canvas_size / 2.0, self.canvas_size / 2.0)
            return ncp, pts, center
        
        ncp, pts = svg_path_to_pydiffvg_points(
            path_str, self.canvas_size, self.max_segments
        )
        
        # 计算路径中心（用于颜色采样）
        center = (pts[:, 0].mean().item(), pts[:, 1].mean().item())
        
        return ncp, pts, center
    
    def has_more(self):
        """是否还有未分配的笔画"""
        return self._current_idx < len(self.stroke_paths)
    
    def __call__(self):
        """
        兼容 pos_init_method 接口：返回 [x, y] 坐标
        用于那些不支持topology但需要fallback的场景
        """
        if self._current_idx < len(self.stroke_paths):
            path_str = self.stroke_paths[self._current_idx]
            if path_str is not None:
                _, pts = svg_path_to_pydiffvg_points(
                    path_str, self.canvas_size, self.max_segments
                )
                cx = pts[:, 0].mean().item()
                cy = pts[:, 1].mean().item()
                return [cx, cy]
        return [self.canvas_size / 2.0, self.canvas_size / 2.0]
