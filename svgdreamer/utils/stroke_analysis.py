#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
笔画分析工具
提供笔画中心线采样、宽度计算等功能
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy import ndimage


def sample_points_along_medians(
    medians: List[List[float]], 
    num_points: int,
    add_jitter: bool = True,
    jitter_std: float = 2.0
) -> List[Tuple[float, float]]:
    """
    沿笔画中心线（medians）采样点
    
    Args:
        medians: 笔画中心线坐标 [[x1, y1], [x2, y2], ...]
        num_points: 要采样的点数
        add_jitter: 是否添加随机抖动（避免过于规则）
        jitter_std: 抖动标准差
        
    Returns:
        采样点列表 [(x1, y1), (x2, y2), ...]
    """
    if not medians or len(medians) == 0:
        return []
    
    # 将medians转换为numpy数组
    medians_array = np.array(medians)  # shape: (N, 2)
    
    if len(medians_array) < 2:
        # 如果只有一个点，重复采样
        points = [tuple(medians_array[0]) for _ in range(num_points)]
        return points
    
    # 计算每段的累积长度
    segments = medians_array[1:] - medians_array[:-1]  # shape: (N-1, 2)
    segment_lengths = np.linalg.norm(segments, axis=1)  # shape: (N-1,)
    cumulative_lengths = np.concatenate([[0], np.cumsum(segment_lengths)])
    total_length = cumulative_lengths[-1]
    
    if total_length < 1e-6:
        # 所有点重合
        points = [tuple(medians_array[0]) for _ in range(num_points)]
        return points
    
    # 均匀采样距离
    sample_distances = np.linspace(0, total_length, num_points)
    
    sampled_points = []
    for dist in sample_distances:
        # 找到对应的线段
        segment_idx = np.searchsorted(cumulative_lengths, dist, side='right') - 1
        segment_idx = max(0, min(segment_idx, len(medians_array) - 2))
        
        # 在线段内插值
        local_dist = dist - cumulative_lengths[segment_idx]
        segment_length = segment_lengths[segment_idx]
        
        if segment_length < 1e-6:
            t = 0
        else:
            t = local_dist / segment_length
        
        # 线性插值
        p1 = medians_array[segment_idx]
        p2 = medians_array[segment_idx + 1]
        point = p1 + t * (p2 - p1)
        
        # 添加随机抖动（避免过于规则）
        if add_jitter:
            jitter = np.random.normal(0, jitter_std, 2)
            point = point + jitter
        
        sampled_points.append((float(point[0]), float(point[1])))
    
    return sampled_points


def compute_stroke_width_field(mask: np.ndarray) -> np.ndarray:
    """
    计算笔画mask的宽度场（距离变换）
    
    Args:
        mask: 二值mask，1=笔画区域，0=背景
        
    Returns:
        宽度场，值越大表示离边缘越远（即笔画越粗）
    """
    # 距离变换：计算每个前景点到最近背景点的距离
    width_field = ndimage.distance_transform_edt(mask)
    return width_field


def get_stroke_skeleton(mask: np.ndarray, method: str = 'medial_axis') -> np.ndarray:
    """
    提取笔画骨架
    
    Args:
        mask: 二值mask，1=笔画区域，0=背景
        method: 骨架提取方法
            - 'medial_axis': 中轴变换（快速，推荐）
            - 'thin': 形态学细化（慢但精确）
    
    Returns:
        骨架mask
    """
    if method == 'medial_axis':
        from skimage.morphology import medial_axis
        skeleton = medial_axis(mask)
    elif method == 'thin':
        from skimage.morphology import thin
        skeleton = thin(mask)
    else:
        raise ValueError(f"Unknown skeleton method: {method}")
    
    return skeleton.astype(np.uint8)


def sample_points_around_skeleton(
    skeleton_points: List[Tuple[float, float]],
    num_additional_points: int,
    offset_range: Tuple[float, float] = (-5, 5)
) -> List[Tuple[float, float]]:
    """
    在骨架点周围采样额外的点（用于主体层）
    
    Args:
        skeleton_points: 骨架点列表
        num_additional_points: 要采样的额外点数
        offset_range: 偏移范围 (min, max)
        
    Returns:
        额外采样点列表
    """
    if not skeleton_points:
        return []
    
    additional_points = []
    for _ in range(num_additional_points):
        # 随机选择一个骨架点
        base_point = skeleton_points[np.random.randint(0, len(skeleton_points))]
        
        # 添加随机偏移
        offset_x = np.random.uniform(offset_range[0], offset_range[1])
        offset_y = np.random.uniform(offset_range[0], offset_range[1])
        
        new_point = (
            base_point[0] + offset_x,
            base_point[1] + offset_y
        )
        additional_points.append(new_point)
    
    return additional_points


def clip_points_to_mask(
    points: List[Tuple[float, float]], 
    mask: np.ndarray
) -> List[Tuple[float, float]]:
    """
    裁剪点到mask内部
    
    Args:
        points: 点列表 [(x, y), ...]
        mask: 二值mask，1=有效区域，0=背景
        
    Returns:
        裁剪后的点列表（只保留mask内的点）
    """
    H, W = mask.shape
    clipped_points = []
    
    for x, y in points:
        # 边界检查
        xi = int(round(x))
        yi = int(round(y))
        
        if 0 <= xi < W and 0 <= yi < H:
            if mask[yi, xi] > 0:
                clipped_points.append((x, y))
            else:
                # 如果点不在mask内，尝试找到最近的mask内的点
                # 简单策略：在小范围内搜索
                found = False
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        ni, nj = yi + dy, xi + dx
                        if 0 <= ni < H and 0 <= nj < W and mask[ni, nj] > 0:
                            clipped_points.append((float(nj), float(ni)))
                            found = True
                            break
                    if found:
                        break
    
    return clipped_points


def compute_median_length(medians: List[List[float]]) -> float:
    """
    计算中心线的总长度
    
    Args:
        medians: 笔画中心线坐标
        
    Returns:
        总长度
    """
    if not medians or len(medians) < 2:
        return 0.0
    
    medians_array = np.array(medians)
    segments = medians_array[1:] - medians_array[:-1]
    segment_lengths = np.linalg.norm(segments, axis=1)
    return float(np.sum(segment_lengths))

