#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
创新初始化方法
包括：分层渐进初始化等
"""

import os
import json
import numpy as np
from typing import List, Tuple, Optional, Dict
from PIL import Image

from svgdreamer.utils.stroke_analysis import (
    sample_points_along_medians,
    sample_points_around_skeleton,
    clip_points_to_mask,
    compute_median_length
)


class HierarchicalProgressiveInit:
    """
    分层渐进初始化
    
    核心思想：
    - Level 1（骨架层）：沿笔画中心线采样，建立基本结构（65%的点）
    - Level 2（主体层）：在骨架周围均匀采样，填充主体区域（35%的点）
    
    用法:
        init_method = HierarchicalProgressiveInit(
            mask_path="path/to/mask.png",
            region_info_path="path/to/region_info.json",
            canvas_width=600,
            canvas_height=600,
            skeleton_ratio=0.65,
            body_ratio=0.35
        )
        coord = init_method()  # 返回 [x, y]
    """
    
    def __init__(
        self,
        mask_path: str,
        canvas_width: int,
        canvas_height: int,
        region_info_path: Optional[str] = None,
        skeleton_ratio: float = 0.65,
        body_ratio: float = 0.35,
        invert: bool = False,
        add_jitter: bool = True,
        jitter_std: float = 2.0,
        body_offset_range: Tuple[float, float] = (-8, 8)
    ):
        """
        Args:
            mask_path: 掩码图像路径（合并的笔画mask）
            canvas_width: 画布宽度
            canvas_height: 画布高度
            region_info_path: region_info.json路径（包含medians信息）
                            如果为None，则尝试从mask_path同目录查找
            skeleton_ratio: 骨架层采样点比例（0-1）
            body_ratio: 主体层采样点比例（0-1）
            invert: 是否反转掩码
            add_jitter: 骨架层是否添加随机抖动
            jitter_std: 抖动标准差
            body_offset_range: 主体层偏移范围
        """
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.skeleton_ratio = skeleton_ratio
        self.body_ratio = body_ratio
        self.add_jitter = add_jitter
        self.jitter_std = jitter_std
        self.body_offset_range = body_offset_range
        
        # 加载mask
        mask_img = Image.open(mask_path).convert('L')
        mask_img = mask_img.resize((canvas_width, canvas_height), Image.LANCZOS)
        mask_array = np.array(mask_img)
        
        # 二值化
        if invert:
            self.mask = (mask_array >= 128).astype(np.uint8)
        else:
            self.mask = (mask_array < 128).astype(np.uint8)
        
        # 获取所有有效坐标（用于fallback）
        self.valid_coords = np.argwhere(self.mask > 0)  # [N, 2] -> (y, x)
        
        if len(self.valid_coords) == 0:
            raise ValueError(f"掩码图像 {mask_path} 中没有有效区域！")
        
        # 加载region_info，提取medians
        self.medians_list = []
        if region_info_path is None:
            # 尝试自动查找
            mask_dir = os.path.dirname(mask_path)
            candidate = os.path.join(mask_dir, "region_info.json")
            if os.path.exists(candidate):
                region_info_path = candidate
        
        if region_info_path and os.path.exists(region_info_path):
            with open(region_info_path, 'r', encoding='utf-8') as f:
                region_info = json.load(f)
            
            # 提取所有笔画的medians
            for stroke_key in sorted(region_info.keys()):
                stroke_data = region_info[stroke_key]
                if 'medians' in stroke_data and stroke_data['medians']:
                    self.medians_list.append(stroke_data['medians'])
            
            print(f"[HierarchicalProgressiveInit] 加载了 {len(self.medians_list)} 个笔画的中心线")
        else:
            print(f"[HierarchicalProgressiveInit] 警告: 未找到region_info.json，将使用fallback采样")
        
        # 预计算采样点池
        self._prepare_sampling_pool()
        
        print(f"[HierarchicalProgressiveInit] 骨架层: {len(self.skeleton_points)} 点")
        print(f"[HierarchicalProgressiveInit] 主体层: {len(self.body_points)} 点")
        print(f"[HierarchicalProgressiveInit] 有效采样点总数: {len(self.all_sampling_points)}")
    
    def _prepare_sampling_pool(self):
        """预计算采样点池"""
        self.skeleton_points = []
        self.body_points = []
        
        # Level 1: 骨架层 - 沿中心线采样
        if self.medians_list:
            # 计算每个笔画应分配的骨架点数（按中心线长度加权）
            median_lengths = [compute_median_length(m) for m in self.medians_list]
            total_median_length = sum(median_lengths)
            
            # 预估总点数（基于mask区域大小）
            estimated_total_points = int(len(self.valid_coords) * 0.3)  # 约30%的mask像素
            skeleton_total = int(estimated_total_points * self.skeleton_ratio)
            
            if total_median_length > 0:
                for medians, length in zip(self.medians_list, median_lengths):
                    # 按长度比例分配点数
                    num_points = max(5, int(skeleton_total * length / total_median_length))
                    points = sample_points_along_medians(
                        medians, 
                        num_points, 
                        add_jitter=self.add_jitter,
                        jitter_std=self.jitter_std
                    )
                    self.skeleton_points.extend(points)
            
            # 裁剪到mask内
            self.skeleton_points = clip_points_to_mask(self.skeleton_points, self.mask)
        
        # 如果骨架点太少，从骨架点附近采样补充
        min_skeleton_points = max(100, int(len(self.valid_coords) * 0.1))
        if len(self.skeleton_points) < min_skeleton_points:
            if len(self.skeleton_points) > 0:
                print(f"[HierarchicalProgressiveInit] 骨架点不足，从骨架点附近采样补充")
                deficit = min_skeleton_points - len(self.skeleton_points)
                # 从现有骨架点附近采样
                additional_points = sample_points_around_skeleton(
                    self.skeleton_points,
                    deficit,
                    offset_range=self.body_offset_range
                )
                # 裁剪到mask内
                additional_points = clip_points_to_mask(additional_points, self.mask)
                self.skeleton_points.extend(additional_points)
            else:
                # 如果完全没有骨架点，fallback到mask随机采样
                print(f"[HierarchicalProgressiveInit] 骨架点为空，从mask随机采样补充")
                deficit = min_skeleton_points
                indices = np.random.choice(len(self.valid_coords), size=deficit, replace=False)
                for idx in indices:
                    y, x = self.valid_coords[idx]
                    self.skeleton_points.append((float(x), float(y)))
        
        # Level 2: 主体层 - 在骨架周围采样
        if self.skeleton_points:
            estimated_total_points = int(len(self.valid_coords) * 0.3)
            body_total = int(estimated_total_points * self.body_ratio)
            
            body_points_raw = sample_points_around_skeleton(
                self.skeleton_points,
                body_total,
                offset_range=self.body_offset_range
            )
            # 裁剪到mask内
            self.body_points = clip_points_to_mask(body_points_raw, self.mask)
        
        # 如果主体点太少，从mask中随机采样补充
        min_body_points = max(50, int(len(self.valid_coords) * 0.05))
        if len(self.body_points) < min_body_points:
            deficit = min_body_points - len(self.body_points)
            indices = np.random.choice(len(self.valid_coords), size=deficit, replace=False)
            for idx in indices:
                y, x = self.valid_coords[idx]
                self.body_points.append((float(x), float(y)))
        
        # 合并所有采样点
        self.all_sampling_points = self.skeleton_points + self.body_points
        
        # 如果采样点仍然为空（极端情况），使用fallback
        if len(self.all_sampling_points) == 0:
            print("[HierarchicalProgressiveInit] 警告: 采样点为空，使用全mask采样")
            for y, x in self.valid_coords:
                self.all_sampling_points.append((float(x), float(y)))
        
        # 打乱顺序
        np.random.shuffle(self.all_sampling_points)
        
        self.sample_idx = 0
    
    def __call__(self) -> List[float]:
        """
        返回一个采样点 [x, y]
        
        策略：
        - 循环使用预计算的采样点池
        - 保证骨架层和主体层的比例
        """
        if self.sample_idx >= len(self.all_sampling_points):
            # 重新打乱
            np.random.shuffle(self.all_sampling_points)
            self.sample_idx = 0
        
        x, y = self.all_sampling_points[self.sample_idx]
        self.sample_idx += 1
        
        return [float(x), float(y)]


class AttentionHybridInit:
    """
    注意力引导混合初始化（未来扩展）
    
    TODO: 结合SD模型的attention map进行采样
    """
    pass


class StrokeOrderInit:
    """
    时序笔顺初始化（未来扩展）
    
    TODO: 按笔顺顺序初始化，模拟书写过程
    """
    pass

