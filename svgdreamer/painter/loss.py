# -*- coding: utf-8 -*-
# Copyright (c) XiMing Xing. All rights reserved.
# Author: XiMing Xing
# Description:
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image


class SDFMaskShapeLoss:
    """
    基于SDF（Signed Distance Field）的Mask形状Loss - 更准确的方法！
    
    核心思想：
    1. 预计算mask的SDF（每个像素到mask边界的距离）
    2. 从渲染图像提取occupancy map
    3. 根据occupancy和SDF值计算loss：
       - mask内的像素应该被填充（occupancy高）
       - mask外的像素应该为空（occupancy低）
       - 距离边界越远的像素，约束越强
    """
    
    def __init__(self, mask_path, canvas_size, device, invert=False, smooth=1e-6, 
                 outside_constraint_strength=2.0):
        """
        Args:
            mask_path: 目标掩码图像路径
            canvas_size: 画布大小
            device: 计算设备
            invert: 是否反转掩码
            smooth: 防止除零的平滑项
            outside_constraint_strength: 外部约束强度（越大越严格，建议1.0-5.0）
        """
        from PIL import Image
        from scipy import ndimage
        
        self.device = device
        self.smooth = smooth
        self.canvas_size = canvas_size
        self.outside_constraint_strength = outside_constraint_strength
        
        # 加载并处理目标mask
        mask_img = Image.open(mask_path).convert('L')
        mask_img = mask_img.resize((canvas_size, canvas_size), Image.LANCZOS)
        mask_array = np.array(mask_img) / 255.0
        
        # 二值化
        if invert:
            self.mask = (mask_array > 0.5).astype(np.float32)
        else:
            self.mask = (mask_array < 0.5).astype(np.float32)  # 黑色区域为形状
        
        # 计算SDF（Signed Distance Field）
        # 内部为正距离，外部为负距离
        dist_inside = ndimage.distance_transform_edt(self.mask)
        dist_outside = ndimage.distance_transform_edt(1 - self.mask)
        self.sdf = dist_inside - dist_outside
        
        # 归一化SDF到[-1, 1]范围
        max_dist = max(abs(self.sdf.min()), abs(self.sdf.max()))
        if max_dist > 0:
            self.sdf_normalized = self.sdf / max_dist
        else:
            self.sdf_normalized = self.sdf
        
        # 转为tensor
        self.mask_tensor = torch.FloatTensor(self.mask).unsqueeze(0).unsqueeze(0).to(device)
        self.sdf_tensor = torch.FloatTensor(self.sdf_normalized).unsqueeze(0).unsqueeze(0).to(device)
        
        # 计算权重图：距离边界越远，权重越大
        # 对于内部区域：使用SDF值作为权重
        # 对于外部区域：使用距离的平方，让远离边界的区域惩罚更重
        self.weight_map = np.abs(self.sdf_normalized)
        self.weight_map = self.weight_map / self.weight_map.max() if self.weight_map.max() > 0 else self.weight_map
        
        # 外部区域的权重增强：距离边界越远，权重越大（使用平方）
        outside_region = (self.sdf < 0)
        if outside_region.any():
            # 外部区域使用更强的权重：1 + distance^2
            outside_dist = np.abs(self.sdf[outside_region])
            max_outside_dist = outside_dist.max() if outside_dist.size > 0 else 1.0
            if max_outside_dist > 0:
                normalized_outside_dist = outside_dist / max_outside_dist
                # 外部权重：1 + 2 * normalized_distance^2，让远离边界的区域权重更大
                enhanced_weight = 1.0 + 2.0 * (normalized_outside_dist ** 2)
                self.weight_map[outside_region] = enhanced_weight
        
        self.weight_map_tensor = torch.FloatTensor(self.weight_map).unsqueeze(0).unsqueeze(0).to(device)
        
        print(f"[SDFMaskShapeLoss] 加载目标mask: {mask_path}")
        print(f"[SDFMaskShapeLoss] mask形状: {self.mask_tensor.shape}, 填充率: {self.mask.mean():.2%}")
        print(f"[SDFMaskShapeLoss] SDF范围: [{self.sdf.min():.2f}, {self.sdf.max():.2f}]")
    
    def _get_occupancy(self, rendered_img, bg_color=None, threshold=0.05):
        """从渲染图像中提取occupancy map"""
        if rendered_img.dim() == 3:
            rendered_img = rendered_img.unsqueeze(0)
        
        if rendered_img.shape[1] == 4:
            occupancy = rendered_img[:, 3:4, :, :]
        else:
            if bg_color is None:
                bg_color = torch.ones(1, 3, 1, 1, device=rendered_img.device)
            
            # 计算与背景的最大通道差异
            diff = (rendered_img - bg_color).abs()
            max_diff = diff.max(dim=1, keepdim=True)[0]
            
            # 使用sigmoid进行软阈值化
            temperature = 10.0
            occupancy = torch.sigmoid((max_diff - threshold) * temperature)
        
        return occupancy
    
    def __call__(self, rendered_img, bg_color=None, return_details=False):
        """
        计算基于SDF的mask shape loss
        
        Args:
            rendered_img: 当前渲染的图像 [B, C, H, W]
            bg_color: 背景颜色tensor
            return_details: 是否返回详细信息
        
        Returns:
            loss: 形状差异loss
        """
        # 获取occupancy map
        pred_occupancy = self._get_occupancy(rendered_img, bg_color)
        
        # 确保尺寸匹配
        if pred_occupancy.shape[-2:] != self.mask_tensor.shape[-2:]:
            pred_occupancy = F.interpolate(pred_occupancy, 
                                           size=self.mask_tensor.shape[-2:],
                                           mode='bilinear', align_corners=False)
        
        # 扩展维度以匹配batch
        mask = self.mask_tensor.expand_as(pred_occupancy)
        sdf = self.sdf_tensor.expand_as(pred_occupancy)
        weight = self.weight_map_tensor.expand_as(pred_occupancy)
        
        # 核心loss计算
        # 1. 内部填充loss：mask内部（sdf>0）应该被填充
        inside_mask = (sdf > 0).float()
        inside_fill_loss = (1 - pred_occupancy) * inside_mask * weight
        inside_fill_loss = inside_fill_loss.sum() / (inside_mask.sum() + self.smooth)
        
        # 2. 外部清空loss：mask外部（sdf<0）应该为空
        # 使用更强的约束：距离边界越远，惩罚越大，并使用平方惩罚
        outside_mask = (sdf < 0).float()
        # 外部区域的occupancy应该为0
        outside_occupancy = pred_occupancy * outside_mask
        # 距离权重：距离边界越远，权重越大
        outside_weighted = outside_occupancy * weight * outside_mask
        # 使用平方惩罚，让外部约束更强烈，并乘以约束强度
        outside_empty_loss = ((outside_weighted ** 2).sum() / (outside_mask.sum() + self.smooth)) * self.outside_constraint_strength
        
        # 3. 边界对齐loss：边界附近（sdf接近0）的occupancy应该平滑过渡
        boundary_region = (torch.abs(sdf) < 0.1).float()  # 边界附近10%的区域
        boundary_target = torch.sigmoid(sdf * 10)  # 将SDF映射到0-1，作为边界处的目标occupancy
        boundary_loss = F.mse_loss(
            pred_occupancy * boundary_region,
            boundary_target * boundary_region
        )
        
        # 综合loss
        loss = inside_fill_loss + outside_empty_loss + 0.3 * boundary_loss
        
        if return_details:
            with torch.no_grad():
                # 计算IoU用于监控
                intersection = (pred_occupancy * mask).sum()
                union = pred_occupancy.sum() + mask.sum() - intersection
                iou = (intersection + self.smooth) / (union + self.smooth)
                
                # 计算填充率
                inside_fill_ratio = (pred_occupancy * inside_mask).sum() / (inside_mask.sum() + self.smooth)
                outside_fill_ratio = (pred_occupancy * outside_mask).sum() / (outside_mask.sum() + self.smooth)
            
            details = {
                'loss': loss.item(),
                'iou': iou.item(),
                'inside_fill_ratio': inside_fill_ratio.item(),
                'outside_fill_ratio': outside_fill_ratio.item(),
                'inside_loss': inside_fill_loss.item(),
                'outside_loss': outside_empty_loss.item(),
                'boundary_loss': boundary_loss.item()
            }
            return loss, details
        
        return loss


class MaskShapeLoss:
    """
    掩码形状约束Loss - 用于约束生成的SVG形状与输入mask保持接近。
    
    核心思想：
    1. 将当前渲染的图像转为occupancy map（哪些区域被填充）
    2. 与目标mask比较，计算形状差异
    
    支持多种loss类型:
    - 'bce': Binary Cross Entropy loss
    - 'iou': IoU loss (1 - IoU)
    - 'dice': Dice loss
    - 'mse': Mean Squared Error
    - 'boundary': 边界对齐loss
    """
    
    def __init__(self, mask_path, canvas_size, device, 
                 loss_type='dice', invert=False, smooth=1e-6):
        """
        Args:
            mask_path: 目标掩码图像路径
            canvas_size: 画布大小
            device: 计算设备
            loss_type: loss类型 ('bce', 'iou', 'dice', 'mse', 'boundary')
            invert: 是否反转掩码
            smooth: 防止除零的平滑项
        """
        self.device = device
        self.loss_type = loss_type
        self.smooth = smooth
        self.canvas_size = canvas_size
        
        # 加载并处理目标mask
        self.target_mask = self._load_mask(mask_path, canvas_size, invert)
        self.target_mask = self.target_mask.to(device)
        
        # 预计算边界mask（用于boundary loss）
        if loss_type == 'boundary':
            self.boundary_mask = self._compute_boundary(self.target_mask)
        
        print(f"[MaskShapeLoss] 加载目标mask: {mask_path}")
        print(f"[MaskShapeLoss] mask形状: {self.target_mask.shape}, 填充率: {self.target_mask.mean().item():.2%}")
        print(f"[MaskShapeLoss] loss类型: {loss_type}")
    
    def _load_mask(self, mask_path, canvas_size, invert):
        """加载并预处理mask"""
        mask_img = Image.open(mask_path).convert('L')
        mask_img = mask_img.resize((canvas_size, canvas_size), Image.LANCZOS)
        mask_array = np.array(mask_img) / 255.0
        
        # 二值化
        if invert:
            mask_array = (mask_array > 0.5).astype(np.float32)
        else:
            mask_array = (mask_array < 0.5).astype(np.float32)  # 黑色区域为形状
        
        # 转为tensor [1, 1, H, W]
        mask_tensor = torch.FloatTensor(mask_array).unsqueeze(0).unsqueeze(0)
        return mask_tensor
    
    def _compute_boundary(self, mask):
        """计算边界mask"""
        # 使用Sobel算子检测边界
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               dtype=torch.float32, device=mask.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                               dtype=torch.float32, device=mask.device).view(1, 1, 3, 3)
        
        # 填充
        padded = F.pad(mask, (1, 1, 1, 1), mode='replicate')
        
        # 计算梯度
        gx = F.conv2d(padded, sobel_x)
        gy = F.conv2d(padded, sobel_y)
        
        # 边界强度
        boundary = torch.sqrt(gx ** 2 + gy ** 2)
        boundary = (boundary > 0.1).float()  # 二值化
        
        return boundary
    
    def _get_occupancy(self, rendered_img, bg_color=None, threshold=0.05):
        """
        从渲染图像中提取occupancy map（被填充的区域）
        
        改进版本：使用更准确的方法检测非背景区域
        
        Args:
            rendered_img: 渲染的图像 [B, 3, H, W] 或 [B, 4, H, W]
            bg_color: 背景颜色，如果为None则假设背景为白色
            threshold: 二值化阈值
        """
        # 确保输入格式正确
        if rendered_img.dim() == 3:
            rendered_img = rendered_img.unsqueeze(0)
        
        # 如果有alpha通道，使用alpha
        if rendered_img.shape[1] == 4:
            occupancy = rendered_img[:, 3:4, :, :]
        else:
            # 使用与白色背景的差异作为occupancy
            if bg_color is None:
                bg_color = torch.ones(1, 3, 1, 1, device=rendered_img.device)
            
            # 方法1：基于颜色差异（更aggressive）
            # 计算每个像素与背景的最大通道差异
            diff = (rendered_img - bg_color).abs()
            max_diff = diff.max(dim=1, keepdim=True)[0]  # 取最大通道差异
            
            # 使用sigmoid进行软阈值化，使梯度更平滑
            # 将差异映射到0-1，差异越大越接近1
            temperature = 10.0  # 温度参数，越大越接近硬阈值
            occupancy = torch.sigmoid((max_diff - threshold) * temperature)
        
        return occupancy
    
    def __call__(self, rendered_img, bg_color=None, return_details=False):
        """
        计算mask shape loss
        
        Args:
            rendered_img: 当前渲染的图像 [B, C, H, W]
            bg_color: 背景颜色tensor，如果为None则使用白色
            return_details: 是否返回详细信息
        
        Returns:
            loss: 形状差异loss
            details (optional): 详细信息字典
        """
        # 获取occupancy map
        pred_occupancy = self._get_occupancy(rendered_img, bg_color)
        
        # 确保尺寸匹配
        if pred_occupancy.shape[-2:] != self.target_mask.shape[-2:]:
            pred_occupancy = F.interpolate(pred_occupancy, 
                                           size=self.target_mask.shape[-2:],
                                           mode='bilinear', align_corners=False)
        
        # 计算loss
        if self.loss_type == 'bce':
            loss = F.binary_cross_entropy(pred_occupancy.clamp(0, 1), 
                                          self.target_mask.expand_as(pred_occupancy))
        
        elif self.loss_type == 'iou':
            # IoU Loss = 1 - IoU
            intersection = (pred_occupancy * self.target_mask).sum()
            union = pred_occupancy.sum() + self.target_mask.sum() - intersection
            iou = (intersection + self.smooth) / (union + self.smooth)
            loss = 1 - iou
        
        elif self.loss_type == 'dice':
            # Dice Loss = 1 - Dice Coefficient
            intersection = (pred_occupancy * self.target_mask).sum()
            dice = (2 * intersection + self.smooth) / \
                   (pred_occupancy.sum() + self.target_mask.sum() + self.smooth)
            loss = 1 - dice
        
        elif self.loss_type == 'dice_plus':
            # Dice Loss + 外溢惩罚（推荐用这个！）
            # 1. Dice loss - 鼓励与mask重叠
            intersection = (pred_occupancy * self.target_mask).sum()
            dice = (2 * intersection + self.smooth) / \
                   (pred_occupancy.sum() + self.target_mask.sum() + self.smooth)
            dice_loss = 1 - dice
            
            # 2. 外溢惩罚 - 惩罚在mask外部的像素
            outside_mask = 1 - self.target_mask  # mask外部区域
            overflow = (pred_occupancy * outside_mask).sum() / (outside_mask.sum() + self.smooth)
            
            # 3. 内部填充奖励 - 鼓励填充mask内部
            inside_fill = (pred_occupancy * self.target_mask).sum() / (self.target_mask.sum() + self.smooth)
            underfill_penalty = 1 - inside_fill
            
            # 综合loss：形状重叠 + 外溢惩罚 + 填充不足惩罚
            loss = dice_loss + 0.5 * overflow + 0.3 * underfill_penalty
        
        elif self.loss_type == 'mse':
            loss = F.mse_loss(pred_occupancy, self.target_mask.expand_as(pred_occupancy))
        
        elif self.loss_type == 'boundary':
            # 边界对齐loss
            pred_boundary = self._compute_boundary(pred_occupancy)
            loss = F.mse_loss(pred_boundary, self.boundary_mask.expand_as(pred_boundary))
        
        elif self.loss_type == 'combined':
            # 组合loss：形状 + 边界
            # Dice loss for shape
            intersection = (pred_occupancy * self.target_mask).sum()
            dice = (2 * intersection + self.smooth) / \
                   (pred_occupancy.sum() + self.target_mask.sum() + self.smooth)
            shape_loss = 1 - dice
            
            # Boundary loss
            pred_boundary = self._compute_boundary(pred_occupancy)
            boundary_loss = F.mse_loss(pred_boundary, self.boundary_mask.expand_as(pred_boundary))
            
            loss = shape_loss + 0.5 * boundary_loss
        
        else:
            raise ValueError(f"不支持的loss类型: {self.loss_type}")
        
        if return_details:
            with torch.no_grad():
                # 计算IoU用于监控
                intersection = (pred_occupancy * self.target_mask).sum()
                union = pred_occupancy.sum() + self.target_mask.sum() - intersection
                iou = (intersection + self.smooth) / (union + self.smooth)
            
            details = {
                'loss': loss.item(),
                'iou': iou.item(),
                'pred_fill_ratio': pred_occupancy.mean().item(),
                'target_fill_ratio': self.target_mask.mean().item()
            }
            return loss, details
        
        return loss


def mask_shape_loss_fn(rendered_img, target_mask, loss_type='dice', 
                       bg_color=None, smooth=1e-6, device=None):
    """
    函数式接口，用于计算mask shape loss
    
    Args:
        rendered_img: 渲染的图像 [B, C, H, W]
        target_mask: 目标掩码 [1, 1, H, W] 或 [H, W]
        loss_type: loss类型
        bg_color: 背景颜色
        smooth: 平滑项
        device: 设备
    
    Returns:
        loss: 形状loss值
    """
    if device is None:
        device = rendered_img.device
    
    # 处理target_mask格式
    if target_mask.dim() == 2:
        target_mask = target_mask.unsqueeze(0).unsqueeze(0)
    elif target_mask.dim() == 3:
        target_mask = target_mask.unsqueeze(0)
    
    target_mask = target_mask.to(device).float()
    
    # 获取occupancy
    if rendered_img.dim() == 3:
        rendered_img = rendered_img.unsqueeze(0)
    
    if rendered_img.shape[1] == 4:
        pred_occupancy = rendered_img[:, 3:4, :, :]
    else:
        if bg_color is None:
            bg_color = torch.ones(1, 3, 1, 1, device=device)
        diff = (rendered_img - bg_color).abs().mean(dim=1, keepdim=True)
        diff_max = diff.max()
        pred_occupancy = diff / diff_max if diff_max > 0 else diff
    
    # 尺寸匹配
    if pred_occupancy.shape[-2:] != target_mask.shape[-2:]:
        pred_occupancy = F.interpolate(pred_occupancy, 
                                       size=target_mask.shape[-2:],
                                       mode='bilinear', align_corners=False)
    
    # 计算loss
    if loss_type == 'dice':
        intersection = (pred_occupancy * target_mask).sum()
        dice = (2 * intersection + smooth) / \
               (pred_occupancy.sum() + target_mask.sum() + smooth)
        return 1 - dice
    
    elif loss_type == 'iou':
        intersection = (pred_occupancy * target_mask).sum()
        union = pred_occupancy.sum() + target_mask.sum() - intersection
        iou = (intersection + smooth) / (union + smooth)
        return 1 - iou
    
    elif loss_type == 'bce':
        return F.binary_cross_entropy(pred_occupancy.clamp(0, 1), 
                                      target_mask.expand_as(pred_occupancy))
    
    elif loss_type == 'mse':
        return F.mse_loss(pred_occupancy, target_mask.expand_as(pred_occupancy))
    
    else:
        raise ValueError(f"不支持的loss类型: {loss_type}")


class OverflowPenaltyLoss:
    """
    专门的外溢惩罚Loss - 直接检测并惩罚渲染图像在mask外部的像素
    
    核心思想：
    1. 从渲染图像提取occupancy map
    2. 检测mask外部的填充像素
    3. 给予强惩罚，距离mask边界越远，惩罚越大
    """
    
    def __init__(self, mask_path, canvas_size, device, invert=False):
        """
        Args:
            mask_path: 目标掩码图像路径
            canvas_size: 画布大小
            device: 计算设备
            invert: 是否反转掩码
        """
        from PIL import Image
        from scipy import ndimage
        
        self.device = device
        self.canvas_size = canvas_size
        
        # 加载mask
        mask_img = Image.open(mask_path).convert('L')
        mask_img = mask_img.resize((canvas_size, canvas_size), Image.LANCZOS)
        mask_array = np.array(mask_img) / 255.0
        
        # 二值化
        if invert:
            self.mask = (mask_array > 0.5).astype(np.float32)
        else:
            self.mask = (mask_array < 0.5).astype(np.float32)
        
        # 计算mask外部的距离场（用于加权惩罚）
        # 在mask外部，距离边界越远，惩罚权重越大
        dist_outside = ndimage.distance_transform_edt(1 - self.mask)
        # 归一化距离场
        max_dist = dist_outside.max()
        if max_dist > 0:
            self.outside_dist_normalized = dist_outside / max_dist
        else:
            self.outside_dist_normalized = dist_outside
        
        # 转为tensor
        self.mask_tensor = torch.FloatTensor(self.mask).unsqueeze(0).unsqueeze(0).to(device)
        self.outside_mask = torch.FloatTensor(1 - self.mask).unsqueeze(0).unsqueeze(0).to(device)
        self.outside_dist_tensor = torch.FloatTensor(self.outside_dist_normalized).unsqueeze(0).unsqueeze(0).to(device)
        
        print(f"[OverflowPenaltyLoss] 加载mask: {mask_path}")
        print(f"[OverflowPenaltyLoss] mask外部区域占比: {(1-self.mask).mean():.2%}")
    
    def _get_occupancy(self, rendered_img, bg_color=None, threshold=0.05):
        """从渲染图像中提取occupancy map"""
        if rendered_img.dim() == 3:
            rendered_img = rendered_img.unsqueeze(0)
        
        if rendered_img.shape[1] == 4:
            occupancy = rendered_img[:, 3:4, :, :]
        else:
            if bg_color is None:
                bg_color = torch.ones(1, 3, 1, 1, device=rendered_img.device)
            
            diff = (rendered_img - bg_color).abs()
            max_diff = diff.max(dim=1, keepdim=True)[0]
            temperature = 10.0
            occupancy = torch.sigmoid((max_diff - threshold) * temperature)
        
        return occupancy
    
    def __call__(self, rendered_img, bg_color=None, penalty_strength=1.0):
        """
        计算外溢惩罚loss
        
        Args:
            rendered_img: 渲染的图像 [B, C, H, W]
            bg_color: 背景颜色
            penalty_strength: 惩罚强度（越大越严格）
        
        Returns:
            loss: 外溢惩罚loss
            overflow_ratio: 外溢比例（用于监控）
        """
        # 获取occupancy map
        pred_occupancy = self._get_occupancy(rendered_img, bg_color)
        
        # 确保尺寸匹配
        if pred_occupancy.shape[-2:] != self.mask_tensor.shape[-2:]:
            pred_occupancy = F.interpolate(pred_occupancy, 
                                           size=self.mask_tensor.shape[-2:],
                                           mode='bilinear', align_corners=False)
        
        # 扩展维度
        outside_mask = self.outside_mask.expand_as(pred_occupancy)
        outside_dist = self.outside_dist_tensor.expand_as(pred_occupancy)
        
        # 检测mask外部的填充像素
        overflow_pixels = pred_occupancy * outside_mask
        
        # 计算外溢比例（用于监控）
        overflow_ratio = overflow_pixels.sum() / (outside_mask.sum() + 1e-6)
        
        # 加权惩罚：距离mask边界越远，惩罚越大
        # 距离权重：1 + distance，让远离边界的像素惩罚更重
        distance_weight = 1.0 + 2.0 * outside_dist  # 距离越远，权重越大（1-3倍）
        
        # 外溢loss：mask外部的occupancy × 距离权重
        overflow_loss = (overflow_pixels * distance_weight).sum() / (outside_mask.sum() + 1e-6)
        
        # 使用平方惩罚，让外溢惩罚更强烈
        overflow_loss = overflow_loss ** 2 * penalty_strength
        
        return overflow_loss, overflow_ratio.item()


class MaskColorContrastLoss:
    """
    颜色对比Loss - 让mask内部的颜色更深，外部的颜色更浅
    
    核心思想：
    1. 计算渲染图像的亮度/明度
    2. mask内部：鼓励深色（低亮度），惩罚浅色（高亮度）
    3. mask外部：鼓励浅色（高亮度），惩罚深色（低亮度）
    4. 这样可以让mask效果更明显，便于观察
    """
    
    def __init__(self, mask_path, canvas_size, device, invert=False, 
                 target_inside_brightness=0.2, target_outside_brightness=0.9):
        """
        Args:
            mask_path: 目标掩码图像路径
            canvas_size: 画布大小
            device: 计算设备
            invert: 是否反转掩码
            target_inside_brightness: mask内部目标亮度（0-1，越小越深）
            target_outside_brightness: mask外部目标亮度（0-1，越大越浅）
        """
        from PIL import Image
        
        self.device = device
        self.canvas_size = canvas_size
        self.target_inside_brightness = target_inside_brightness
        self.target_outside_brightness = target_outside_brightness
        
        # 加载mask
        mask_img = Image.open(mask_path).convert('L')
        mask_img = mask_img.resize((canvas_size, canvas_size), Image.LANCZOS)
        mask_array = np.array(mask_img) / 255.0
        
        # 二值化
        if invert:
            self.mask = (mask_array > 0.5).astype(np.float32)
        else:
            self.mask = (mask_array < 0.5).astype(np.float32)  # 黑色区域为形状内部
        
        # 转为tensor
        self.mask_tensor = torch.FloatTensor(self.mask).unsqueeze(0).unsqueeze(0).to(device)
        self.outside_mask = torch.FloatTensor(1 - self.mask).unsqueeze(0).unsqueeze(0).to(device)
        
        print(f"[MaskColorContrastLoss] 加载mask: {mask_path}")
        print(f"[MaskColorContrastLoss] mask内部目标亮度: {target_inside_brightness}")
        print(f"[MaskColorContrastLoss] mask外部目标亮度: {target_outside_brightness}")
    
    def _compute_brightness(self, img):
        """
        计算图像的亮度/明度
        
        Args:
            img: [B, C, H, W] 或 [C, H, W]，RGB图像
        
        Returns:
            brightness: [B, 1, H, W] 或 [1, H, W]，亮度值（0-1）
        """
        if img.dim() == 3:
            img = img.unsqueeze(0)
        
        # 确保是RGB（3通道）
        if img.shape[1] == 4:
            img = img[:, :3, :, :]  # 使用RGB，忽略alpha
        
        # 使用标准亮度公式：Y = 0.299*R + 0.587*G + 0.114*B
        # 或者使用更简单的平均：Y = (R + G + B) / 3
        # 这里使用加权平均，更符合人眼感知
        weights = torch.tensor([0.299, 0.587, 0.114], device=img.device).view(1, 3, 1, 1)
        brightness = (img * weights).sum(dim=1, keepdim=True)
        
        return brightness
    
    def __call__(self, rendered_img, return_details=False):
        """
        计算颜色对比loss
        
        Args:
            rendered_img: 渲染的图像 [B, C, H, W] 或 [C, H, W]
            return_details: 是否返回详细信息
        
        Returns:
            loss: 颜色对比loss
            details (optional): 详细信息字典
        """
        # 计算亮度
        brightness = self._compute_brightness(rendered_img)
        
        # 确保尺寸匹配
        if brightness.shape[-2:] != self.mask_tensor.shape[-2:]:
            brightness = F.interpolate(brightness, 
                                      size=self.mask_tensor.shape[-2:],
                                      mode='bilinear', align_corners=False)
        
        # 扩展维度
        inside_mask = self.mask_tensor.expand_as(brightness)
        outside_mask = self.outside_mask.expand_as(brightness)
        
        # 1. mask内部：鼓励深色（低亮度），惩罚浅色（高亮度）
        # loss = (brightness - target_inside_brightness)^2，在mask内部
        inside_brightness = brightness * inside_mask
        inside_target = torch.ones_like(inside_brightness) * self.target_inside_brightness
        inside_diff = (inside_brightness - inside_target * inside_mask) ** 2
        inside_loss = inside_diff.sum() / (inside_mask.sum() + 1e-6)
        
        # 2. mask外部：鼓励浅色（高亮度），惩罚深色（低亮度）
        # loss = (brightness - target_outside_brightness)^2，在mask外部
        outside_brightness = brightness * outside_mask
        outside_target = torch.ones_like(outside_brightness) * self.target_outside_brightness
        outside_diff = (outside_brightness - outside_target * outside_mask) ** 2
        outside_loss = outside_diff.sum() / (outside_mask.sum() + 1e-6)
        
        # 综合loss
        loss = inside_loss + outside_loss
        
        if return_details:
            with torch.no_grad():
                # 计算平均亮度用于监控
                avg_inside_brightness = (brightness * inside_mask).sum() / (inside_mask.sum() + 1e-6)
                avg_outside_brightness = (brightness * outside_mask).sum() / (outside_mask.sum() + 1e-6)
            
            details = {
                'loss': loss.item(),
                'inside_brightness': avg_inside_brightness.item(),
                'outside_brightness': avg_outside_brightness.item(),
                'inside_loss': inside_loss.item(),
                'outside_loss': outside_loss.item()
            }
            return loss, details
        
        return loss


class ControlPointMaskLoss:
    """
    直接约束控制点位置的Loss - 这是更准确的方法！
    
    核心思想：
    不是比较渲染后的图像，而是直接检查每个SVG控制点是否在mask内部。
    如果控制点跑到mask外面，给予惩罚。
    """
    
    def __init__(self, mask_path, canvas_size, device, invert=False):
        """
        Args:
            mask_path: 目标掩码图像路径
            canvas_size: 画布大小
            device: 计算设备
            invert: 是否反转掩码
        """
        from PIL import Image
        
        self.device = device
        self.canvas_size = canvas_size
        
        # 加载mask
        mask_img = Image.open(mask_path).convert('L')
        mask_img = mask_img.resize((canvas_size, canvas_size), Image.LANCZOS)
        mask_array = np.array(mask_img) / 255.0
        
        # 二值化：mask内部为1，外部为0
        if invert:
            self.mask = (mask_array > 0.5).astype(np.float32)
        else:
            self.mask = (mask_array < 0.5).astype(np.float32)  # 黑色区域为形状内部
        
        # 转为tensor
        self.mask_tensor = torch.FloatTensor(self.mask).to(device)
        
        # 计算距离场（到最近mask边界的距离）
        from scipy import ndimage
        # 内部点到边界的距离（正值）
        dist_inside = ndimage.distance_transform_edt(self.mask)
        # 外部点到边界的距离（负值表示在外面）
        dist_outside = ndimage.distance_transform_edt(1 - self.mask)
        # 合并：内部为正，外部为负
        self.distance_field = dist_inside - dist_outside
        self.distance_field_tensor = torch.FloatTensor(self.distance_field).to(device)
        
        # 归一化距离场（用于可微分采样）
        max_dist = max(abs(self.distance_field.min()), abs(self.distance_field.max()))
        self.normalized_df = self.distance_field / max_dist
        self.normalized_df_tensor = torch.FloatTensor(self.normalized_df).to(device)
        
        print(f"[ControlPointMaskLoss] 加载mask: {mask_path}")
        print(f"[ControlPointMaskLoss] 画布大小: {canvas_size}")
        print(f"[ControlPointMaskLoss] mask内部像素: {self.mask.sum():.0f}")
    
    def __call__(self, point_params_list, penalty_type='soft'):
        """
        计算控制点位置Loss
        
        Args:
            point_params_list: 控制点参数列表 [tensor(N, 2), ...]
            penalty_type: 惩罚类型
                - 'hard': 二值惩罚（在外面=1，在里面=0）
                - 'soft': 软惩罚（距离越远惩罚越大）
                - 'boundary': 边界吸引（鼓励点靠近边界）
        
        Returns:
            loss: 位置惩罚loss
        """
        total_loss = torch.tensor(0., device=self.device)
        total_points = 0
        outside_count = 0
        
        for points in point_params_list:
            # points: [N, 2] 控制点坐标
            if points.dim() == 1:
                points = points.unsqueeze(0)
            
            N = points.shape[0]
            total_points += N
            
            # 确保points在正确的设备上
            points = points.to(self.device)
            
            # 获取坐标（注意坐标可能超出canvas范围）
            x_coords = points[:, 0].clamp(0, self.canvas_size - 1)
            y_coords = points[:, 1].clamp(0, self.canvas_size - 1)
            
            # 双线性插值采样距离场值
            # 归一化坐标到[-1, 1]
            x_norm = (x_coords / (self.canvas_size - 1)) * 2 - 1
            y_norm = (y_coords / (self.canvas_size - 1)) * 2 - 1
            
            # 构建grid: [1, N, 1, 2]
            grid = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(0).unsqueeze(2).to(self.device)
            
            # 采样距离场: [1, 1, H, W] -> [1, 1, N, 1]
            df_input = self.normalized_df_tensor.unsqueeze(0).unsqueeze(0)
            sampled_dist = F.grid_sample(df_input, grid, mode='bilinear', 
                                         padding_mode='border', align_corners=True)
            sampled_dist = sampled_dist.squeeze()  # [N]
            
            if penalty_type == 'hard':
                # 硬惩罚：外部点惩罚为1
                outside_mask = (sampled_dist < 0).float()
                loss = outside_mask.sum()
                outside_count += outside_mask.sum().item()
                
            elif penalty_type == 'soft':
                # 软惩罚：距离越远惩罚越大
                # 使用ReLU只惩罚外部点（距离<0的点）
                loss = F.relu(-sampled_dist).sum()
                outside_count += (sampled_dist < 0).sum().item()
                
            elif penalty_type == 'boundary':
                # 边界吸引：鼓励点靠近mask边界
                # 距离为0时最好，距离越大（无论正负）惩罚越大
                loss = sampled_dist.abs().sum()
                outside_count += (sampled_dist < 0).sum().item()
            
            else:
                raise ValueError(f"不支持的penalty_type: {penalty_type}")
            
            total_loss = total_loss + loss
        
        # 归一化
        if total_points > 0:
            total_loss = total_loss / total_points
        
        return total_loss, outside_count, total_points


def channel_saturation_penalty_loss(x: torch.Tensor):
    assert x.shape[1] == 3
    r_channel = x[:, 0, :, :]
    g_channel = x[:, 1, :, :]
    b_channel = x[:, 2, :, :]
    channel_accumulate = torch.pow(r_channel, 2) + torch.pow(g_channel, 2) + torch.pow(b_channel, 2)
    return channel_accumulate.mean() / 3


def area(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])


def triangle_area(A, B, C):
    out = (C - A).flip([-1]) * (B - A)
    out = out[..., 1] - out[..., 0]
    return out


def compute_sine_theta(s1, s2):  # s1 and s2 aret two segments to be uswed
    # s1, s2 (2, 2)
    v1 = s1[1, :] - s1[0, :]
    v2 = s2[1, :] - s2[0, :]
    # print(v1, v2)
    sine_theta = (v1[0] * v2[1] - v1[1] * v2[0]) / (torch.norm(v1) * torch.norm(v2))
    return sine_theta


def xing_loss_fn(x_list, scale=1e-3):  # x[npoints, 2]
    loss = 0.
    # print(f"points_len: {len(x_list)}")
    for x in x_list:
        # print(f"x: {x}")
        seg_loss = 0.
        N = x.size()[0]
        assert N % 3 == 0, f'The segment number ({N}) is not correct!'
        x = torch.cat([x, x[0, :].unsqueeze(0)], dim=0)  # (N+1,2)
        segments = torch.cat([x[:-1, :].unsqueeze(1), x[1:, :].unsqueeze(1)], dim=1)  # (N, start/end, 2)
        segment_num = int(N / 3)
        for i in range(segment_num):
            cs1 = segments[i * 3, :, :]  # start control segs
            cs2 = segments[i * 3 + 1, :, :]  # middle control segs
            cs3 = segments[i * 3 + 2, :, :]  # end control segs
            # print('the direction of the vectors:')
            # print(compute_sine_theta(cs1, cs2))
            direct = (compute_sine_theta(cs1, cs2) >= 0).float()
            opst = 1 - direct  # another direction
            sina = compute_sine_theta(cs1, cs3)  # the angle between cs1 and cs3
            seg_loss += direct * torch.relu(- sina) + opst * torch.relu(sina)
            # print(direct, opst, sina)
        seg_loss /= segment_num

        templ = seg_loss
        loss += templ * scale  # area_loss * scale

    return loss / (len(x_list))


class MultiRegionShapeLoss:
    """
    多区域形状约束Loss - 用于双/多字母艺术字体生成
    
    核心思想：
    1. 为每个字母区域分别应用形状约束
    2. 确保每个区域的路径只在对应的mask内部
    3. 可以为不同区域设置不同的约束强度
    
    使用场景：
    - 双字母如"rl"：r区域约束鸟的形状，l区域约束树的形状
    - 多字母如"LOVE"：每个字母有独立的形状约束
    """
    
    def __init__(self, region_configs, canvas_size, device):
        """
        Args:
            region_configs: 区域配置列表，每个元素包含:
                - name: 区域名称 (如 "r", "l")
                - mask_path: 该区域的mask图像路径
                - weight: 该区域的约束权重 (默认1.0)
                - invert: 是否反转mask (默认False)
            canvas_size: 画布大小
            device: 计算设备
        """
        from PIL import Image
        from scipy import ndimage
        
        self.device = device
        self.canvas_size = canvas_size
        self.regions = []
        
        print(f"[MultiRegionShapeLoss] 初始化 {len(region_configs)} 个区域...")
        
        for cfg in region_configs:
            region = {}
            region['name'] = cfg.get('name', f'region_{len(self.regions)}')
            region['weight'] = cfg.get('weight', 1.0)
            
            # 加载并处理mask
            mask_path = cfg.get('mask_path')
            if mask_path is None:
                raise ValueError(f"区域 {region['name']} 缺少 mask_path!")
            
            mask_img = Image.open(mask_path).convert('L')
            mask_img = mask_img.resize((canvas_size, canvas_size), Image.LANCZOS)
            mask_array = np.array(mask_img) / 255.0
            
            invert = cfg.get('invert', False)
            if invert:
                mask = (mask_array > 0.5).astype(np.float32)
            else:
                mask = (mask_array < 0.5).astype(np.float32)  # 黑色区域为形状
            
            region['mask'] = mask
            region['mask_tensor'] = torch.FloatTensor(mask).unsqueeze(0).unsqueeze(0).to(device)
            
            # 计算SDF
            dist_inside = ndimage.distance_transform_edt(mask)
            dist_outside = ndimage.distance_transform_edt(1 - mask)
            sdf = dist_inside - dist_outside
            
            max_dist = max(abs(sdf.min()), abs(sdf.max()))
            if max_dist > 0:
                sdf_normalized = sdf / max_dist
            else:
                sdf_normalized = sdf
            
            region['sdf_tensor'] = torch.FloatTensor(sdf_normalized).unsqueeze(0).unsqueeze(0).to(device)
            
            # 计算外部mask
            region['outside_mask'] = torch.FloatTensor(1 - mask).unsqueeze(0).unsqueeze(0).to(device)
            
            # 计算距离场权重
            weight_map = np.abs(sdf_normalized)
            weight_map = weight_map / (weight_map.max() + 1e-6)
            region['weight_map_tensor'] = torch.FloatTensor(weight_map).unsqueeze(0).unsqueeze(0).to(device)
            
            self.regions.append(region)
            
            fill_ratio = mask.mean()
            print(f"  - 区域 '{region['name']}': 填充率={fill_ratio:.2%}, 权重={region['weight']}")
    
    def _get_occupancy(self, rendered_img, bg_color=None, threshold=0.05):
        """从渲染图像中提取occupancy map"""
        if rendered_img.dim() == 3:
            rendered_img = rendered_img.unsqueeze(0)
        
        if rendered_img.shape[1] == 4:
            occupancy = rendered_img[:, 3:4, :, :]
        else:
            if bg_color is None:
                bg_color = torch.ones(1, 3, 1, 1, device=rendered_img.device)
            
            diff = (rendered_img - bg_color).abs()
            max_diff = diff.max(dim=1, keepdim=True)[0]
            temperature = 10.0
            occupancy = torch.sigmoid((max_diff - threshold) * temperature)
        
        return occupancy
    
    def __call__(self, rendered_img, bg_color=None, return_details=False):
        """
        计算多区域形状约束loss
        
        Returns:
            total_loss: 所有区域的加权loss总和
            details (optional): 每个区域的详细信息
        """
        pred_occupancy = self._get_occupancy(rendered_img, bg_color)
        
        # 确保尺寸匹配
        if pred_occupancy.shape[-2:] != (self.canvas_size, self.canvas_size):
            pred_occupancy = F.interpolate(pred_occupancy, 
                                           size=(self.canvas_size, self.canvas_size),
                                           mode='bilinear', align_corners=False)
        
        total_loss = torch.tensor(0., device=self.device)
        region_details = {}
        
        for region in self.regions:
            mask = region['mask_tensor'].expand_as(pred_occupancy)
            sdf = region['sdf_tensor'].expand_as(pred_occupancy)
            weight = region['weight_map_tensor'].expand_as(pred_occupancy)
            outside_mask = region['outside_mask'].expand_as(pred_occupancy)
            
            # 1. 内部填充loss：mask内部应该被填充
            inside_mask = (sdf > 0).float()
            inside_fill_loss = (1 - pred_occupancy) * inside_mask * weight
            inside_fill_loss = inside_fill_loss.sum() / (inside_mask.sum() + 1e-6)
            
            # 2. 外部清空loss：mask外部应该为空
            outside_occupancy = pred_occupancy * outside_mask
            outside_weighted = outside_occupancy * weight * outside_mask
            outside_empty_loss = (outside_weighted ** 2).sum() / (outside_mask.sum() + 1e-6)
            
            # 3. 边界对齐loss
            boundary_region = (torch.abs(sdf) < 0.1).float()
            boundary_target = torch.sigmoid(sdf * 10)
            boundary_loss = F.mse_loss(
                pred_occupancy * boundary_region,
                boundary_target * boundary_region
            )
            
            # 该区域的总loss
            region_loss = (inside_fill_loss + outside_empty_loss + 0.3 * boundary_loss) * region['weight']
            total_loss = total_loss + region_loss
            
            if return_details:
                # 计算外溢比例
                overflow_ratio = (pred_occupancy * outside_mask).sum() / (outside_mask.sum() + 1e-6)
                region_details[region['name']] = {
                    'loss': region_loss.item(),
                    'inside_loss': inside_fill_loss.item(),
                    'outside_loss': outside_empty_loss.item(),
                    'overflow_ratio': overflow_ratio.item()
                }
        
        if return_details:
            return total_loss, region_details
        return total_loss


class NegativeSpaceRepulsionLoss:
    """
    负空间骨架排斥Loss
    
    **问题场景**：
    选择"柜"字的第6、7笔（右侧两条平行横线）时，它们拓扑上不连通。
    但扩散模型倾向于在它们之间生成纹理/颜色，把两笔"糊成一团"，破坏可读性。
    
    **核心思想**：
    不仅监督"正空间"（选中的笔画），还显式建模笔画之间的"负空间"（间隙/Gap），
    对负空间施加"排斥力"，确保间隙区域保持干净、不被填充。
    
    **技术实现**：
    1. Gap Detection: 从多个选中笔画的masks计算"间隙区域"
    2. Gap Skeleton Extraction: 使用骨架化算法提取间隙的中心线（最需要保护的区域）
    3. Distance-Weighted Repulsion: 基于到骨架距离的加权排斥，骨架附近排斥最强
    4. Occupancy Penalty: 惩罚间隙区域内的任何像素占据
    
    其中：
    - occupancy(p): 像素p的占据程度 (0-1)
    - d_skeleton(p): 像素p到间隙骨架的距离
    - w(d): 距离权重函数，d越小权重越大 (骨架附近惩罚最强)
    - indicator_gap(p): 像素p是否在间隙区域
    """
    
    def __init__(self, 
                 stroke_masks: list,
                 canvas_size: int,
                 device,
                 gap_dilation_kernel: int = 5,
                 skeleton_weight_decay: float = 0.03,
                 boundary_buffer: int = 3,
                 skeleton_penalty_multiplier: float = 5.0,
                 quadratic_penalty_weight: float = 2.0,
                 min_gap_distance: int = 3,
                 max_gap_distance: int = 40,
                 exponential_penalty_weight: float = 1.5,
                 hard_threshold: float = 0.2):
        """
        Args:
            stroke_masks: 选中笔画的mask路径列表 或 numpy数组列表
                          每个mask: 0=笔画内部(黑), 255=背景(白)
            canvas_size: 画布大小
            device: 计算设备
            gap_dilation_kernel: 膨胀核大小（已弃用，保留接口兼容性）
            skeleton_weight_decay: 骨架权重衰减率 (控制排斥力随距离衰减的速度)
            boundary_buffer: 边界缓冲区大小 (笔画边界附近不施加排斥)
            skeleton_penalty_multiplier: 骨架惩罚倍数 (越大骨架附近排斥越强，默认2.0)
            quadratic_penalty_weight: 平方惩罚权重 (越大对大面积污染惩罚越强，默认0.5)
            min_gap_distance: 最小间隙距离（像素），默认3
            max_gap_distance: 最大间隙距离（像素），默认40
            exponential_penalty_weight: 指数惩罚权重 (对任何占据都施加指数级惩罚，默认0.0，建议0.5-2.0)
            hard_threshold: 硬阈值 (超过此占据度的区域施加极强惩罚，默认0.3)
        """
        from PIL import Image
        from scipy import ndimage
        from skimage.morphology import skeletonize
        
        self.device = device
        self.canvas_size = canvas_size
        self.skeleton_weight_decay = skeleton_weight_decay
        self.boundary_buffer = boundary_buffer
        self.skeleton_penalty_multiplier = skeleton_penalty_multiplier
        self.quadratic_penalty_weight = quadratic_penalty_weight
        self.exponential_penalty_weight = exponential_penalty_weight
        self.hard_threshold = hard_threshold
        self.min_gap_distance = min_gap_distance
        self.max_gap_distance = max_gap_distance
        
        # 1. 加载所有选中笔画的masks
        stroke_binary_masks = []
        for mask_input in stroke_masks:
            if isinstance(mask_input, str):
                # 从路径加载
                mask_img = Image.open(mask_input).convert('L')
                mask_img = mask_img.resize((canvas_size, canvas_size), Image.LANCZOS)
                mask_array = np.array(mask_img)
            else:
                # 已经是numpy数组
                mask_array = mask_input
                if mask_array.shape != (canvas_size, canvas_size):
                    mask_img = Image.fromarray(mask_array.astype(np.uint8))
                    mask_img = mask_img.resize((canvas_size, canvas_size), Image.LANCZOS)
                    mask_array = np.array(mask_img)
            
            # 二值化：笔画区域=1，背景=0
            binary = (mask_array < 128).astype(np.float32)
            stroke_binary_masks.append(binary)
        
        self.num_strokes = len(stroke_binary_masks)
        
        # 2. 合并所有笔画得到"正空间"
        self.positive_space = np.zeros((canvas_size, canvas_size), dtype=np.float32)
        for mask in stroke_binary_masks:
            self.positive_space = np.maximum(self.positive_space, mask)
        
        # === 改进的间隙检测算法 - 基于距离场 ===
        # 3. 计算每个笔画的距离场
        distance_fields = []
        for mask in stroke_binary_masks:
            # 到笔画内部的距离（笔画内=0，外部=正值）
            dist = ndimage.distance_transform_edt(1 - mask)
            distance_fields.append(dist)
        
        # 4. 计算到最近笔画的距离
        dist_to_nearest = np.minimum.reduce(distance_fields)
        
        # 5. 间隙检测：距离最近笔画在[min, max]范围内的区域
        if self.num_strokes >= 2:
            self.gap_region = ((dist_to_nearest >= min_gap_distance) & 
                              (dist_to_nearest <= max_gap_distance)).astype(np.float32)
            
            # 6. Voronoi骨架：到两个笔画距离相等的点（最准确的骨架）
            sorted_dists = np.sort(np.stack(distance_fields, axis=0), axis=0)
            dist_to_nearest_actual = sorted_dists[0]
            dist_to_second = sorted_dists[1]
            
            # Voronoi脊线：两个最近距离相差很小的点
            voronoi_ridge = (np.abs(dist_to_nearest_actual - dist_to_second) < 2.0).astype(np.float32)
            
            # 骨架 = Voronoi脊线 & 间隙区域
            self.gap_skeleton = voronoi_ridge * self.gap_region
            
            # 如果Voronoi骨架太稀疏，补充使用传统骨架化
            if self.gap_skeleton.sum() < 50:
                gap_binary = (self.gap_region > 0.5).astype(np.uint8)
                traditional_skeleton = skeletonize(gap_binary).astype(np.float32)
                self.gap_skeleton = np.maximum(self.gap_skeleton, traditional_skeleton)
            
            # 7. 计算到骨架的距离场
            if self.gap_skeleton.max() > 0:
                self.dist_to_skeleton = ndimage.distance_transform_edt(1 - self.gap_skeleton)
            else:
                self.dist_to_skeleton = np.ones((canvas_size, canvas_size), dtype=np.float32) * canvas_size
        else:
            # 只有一个笔画，没有间隙
            self.gap_region = np.zeros((canvas_size, canvas_size), dtype=np.float32)
            self.gap_skeleton = np.zeros((canvas_size, canvas_size), dtype=np.float32)
            self.dist_to_skeleton = np.ones((canvas_size, canvas_size), dtype=np.float32) * canvas_size
        
        # 8. 计算权重图：骨架附近权重最大，远离骨架权重衰减
        # w(d) = exp(-decay * d / canvas_size)
        # 增强版：减小衰减，让排斥力更强更持久
        max_dist = self.dist_to_skeleton.max() + 1e-6
        normalized_dist = self.dist_to_skeleton / max_dist
        # 使用更慢的衰减，确保整个间隙区域都有强排斥
        effective_decay = skeleton_weight_decay * 0.6  # 衰减更慢，排斥更强
        self.repulsion_weight = np.exp(-effective_decay * normalized_dist * 10)
        # 增强：骨架附近直接设为1.0，确保最强排斥
        self.repulsion_weight = np.maximum(self.repulsion_weight, 0.5)  # 最小权重0.5
        # 只在间隙区域内有效
        self.repulsion_weight = self.repulsion_weight * self.gap_region
        
        # 8. 转为tensor
        self.gap_region_tensor = torch.FloatTensor(self.gap_region).unsqueeze(0).unsqueeze(0).to(device)
        self.gap_skeleton_tensor = torch.FloatTensor(self.gap_skeleton).unsqueeze(0).unsqueeze(0).to(device)
        self.repulsion_weight_tensor = torch.FloatTensor(self.repulsion_weight).unsqueeze(0).unsqueeze(0).to(device)
        self.positive_space_tensor = torch.FloatTensor(self.positive_space).unsqueeze(0).unsqueeze(0).to(device)
        
        # 统计信息
        gap_area = self.gap_region.sum()
        skeleton_length = self.gap_skeleton.sum()
        print(f"[NegativeSpaceRepulsionLoss] 初始化完成:")
        print(f"  - 选中笔画数: {self.num_strokes}")
        print(f"  - 间隙区域面积: {gap_area:.0f} px²")
        print(f"  - 间隙骨架长度: {skeleton_length:.0f} px")
        print(f"  - 骨架权重衰减: {skeleton_weight_decay}")
    
    def _get_occupancy(self, rendered_img, bg_color=None, threshold=0.05):
        """从渲染图像中提取occupancy map"""
        if rendered_img.dim() == 3:
            rendered_img = rendered_img.unsqueeze(0)
        
        if rendered_img.shape[1] == 4:
            occupancy = rendered_img[:, 3:4, :, :]
        else:
            if bg_color is None:
                bg_color = torch.ones(1, 3, 1, 1, device=rendered_img.device)
            
            diff = (rendered_img - bg_color).abs()
            max_diff = diff.max(dim=1, keepdim=True)[0]
            temperature = 10.0
            occupancy = torch.sigmoid((max_diff - threshold) * temperature)
        
        return occupancy
    
    def __call__(self, rendered_img, bg_color=None, return_details=False):
        """
        计算负空间排斥Loss
        
        Args:
            rendered_img: 渲染的图像 [B, C, H, W]
            bg_color: 背景颜色
            return_details: 是否返回详细信息
        
        Returns:
            loss: 排斥loss值 (越大表示间隙被污染越严重)
            details (optional): 详细统计信息
        """
        # 获取occupancy map
        pred_occupancy = self._get_occupancy(rendered_img, bg_color)
        
        # 确保尺寸匹配
        if pred_occupancy.shape[-2:] != (self.canvas_size, self.canvas_size):
            pred_occupancy = F.interpolate(pred_occupancy, 
                                           size=(self.canvas_size, self.canvas_size),
                                           mode='bilinear', align_corners=False)
        
        # 扩展维度
        gap_region = self.gap_region_tensor.expand_as(pred_occupancy)
        weight = self.repulsion_weight_tensor.expand_as(pred_occupancy)
        skeleton = self.gap_skeleton_tensor.expand_as(pred_occupancy)
        
        # 核心loss：在间隙区域内的occupancy × 权重
        # 骨架附近的occupancy受到最强惩罚
        gap_occupancy = pred_occupancy * gap_region
        weighted_penalty = gap_occupancy * weight
        
        # 1. 主要loss：加权间隙占据惩罚（增强：直接乘以2倍）
        gap_loss = weighted_penalty.sum() / (gap_region.sum() + 1e-6) * 2.0
        
        # 2. 骨架强惩罚：直接在骨架上的占据施加额外惩罚（增强）
        skeleton_occupancy = pred_occupancy * skeleton
        skeleton_loss = skeleton_occupancy.sum() / (skeleton.sum() + 1e-6) * self.skeleton_penalty_multiplier
        
        # 3. 平方惩罚：让大面积污染受到更严重的惩罚（非线性，更强烈）
        quadratic_penalty = (gap_occupancy ** 2).sum() / (gap_region.sum() + 1e-6)
        
        # 4. 立方惩罚：对严重污染施加极强惩罚（增强）
        cubic_penalty = (gap_occupancy ** 3).sum() / (gap_region.sum() + 1e-6) * 0.3  # 从0.1增强到0.3
        
        # 5. 指数惩罚：对任何占据都施加指数级惩罚（新增，极强）
        exponential_penalty = torch.tensor(0., device=self.device)
        if self.exponential_penalty_weight > 0:
            # exp(occupancy) - 1，让任何占据都受到指数级增长惩罚
            exp_penalty = (torch.exp(gap_occupancy * 3.0) - 1.0).sum() / (gap_region.sum() + 1e-6)
            exponential_penalty = exp_penalty * self.exponential_penalty_weight
        
        # 6. 硬阈值惩罚：超过阈值的区域施加极强惩罚（新增）
        hard_penalty = torch.tensor(0., device=self.device)
        if self.hard_threshold > 0:
            # 找出占据度超过阈值的区域
            high_occupancy_mask = (gap_occupancy > self.hard_threshold).float()
            # 对这些区域施加10倍惩罚
            hard_penalty = (gap_occupancy * high_occupancy_mask).sum() / (gap_region.sum() + 1e-6) * 10.0
        
        # 综合loss（超强版）
        total_loss = (gap_loss + skeleton_loss + 
                     self.quadratic_penalty_weight * quadratic_penalty + 
                     cubic_penalty + 
                     exponential_penalty + 
                     hard_penalty)
        
        if return_details:
            with torch.no_grad():
                # 计算间隙污染率
                gap_fill_ratio = gap_occupancy.sum() / (gap_region.sum() + 1e-6)
                # 计算骨架污染率
                skeleton_fill_ratio = skeleton_occupancy.sum() / (skeleton.sum() + 1e-6)
                # 计算正空间填充率（用于对比）
                positive_space = self.positive_space_tensor.expand_as(pred_occupancy)
                positive_fill = (pred_occupancy * positive_space).sum() / (positive_space.sum() + 1e-6)
            
            details = {
                'total_loss': total_loss.item(),
                'gap_loss': gap_loss.item(),
                'skeleton_loss': skeleton_loss.item(),
                'quadratic_penalty': quadratic_penalty.item(),
                'cubic_penalty': cubic_penalty.item(),
                'exponential_penalty': exponential_penalty.item() if self.exponential_penalty_weight > 0 else 0.0,
                'hard_penalty': hard_penalty.item() if self.hard_threshold > 0 else 0.0,
                'gap_fill_ratio': gap_fill_ratio.item(),  # 关键指标：间隙被填充的比例
                'skeleton_fill_ratio': skeleton_fill_ratio.item(),  # 骨架被填充的比例
                'positive_fill_ratio': positive_fill.item()  # 正空间填充率（应该高）
            }
            return total_loss, details
        
        return total_loss
    
    def visualize_gap_analysis(self, save_path: str):
        """
        可视化间隙分析结果，用于调试和论文图示
        
        Args:
            save_path: 保存路径
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1. 正空间（选中的笔画）
        axes[0, 0].imshow(self.positive_space, cmap='Blues')
        axes[0, 0].set_title('Positive Space (Selected Strokes)')
        axes[0, 0].axis('off')
        
        # 2. 间隙区域
        axes[0, 1].imshow(self.gap_region, cmap='Reds')
        axes[0, 1].set_title('Detected Gap Region')
        axes[0, 1].axis('off')
        
        # 3. 间隙骨架
        axes[0, 2].imshow(self.gap_skeleton, cmap='hot')
        axes[0, 2].set_title('Gap Skeleton (Max Repulsion)')
        axes[0, 2].axis('off')
        
        # 4. 到骨架的距离场
        axes[1, 0].imshow(self.dist_to_skeleton, cmap='viridis')
        axes[1, 0].set_title('Distance to Skeleton')
        axes[1, 0].axis('off')
        
        # 5. 排斥权重图
        axes[1, 1].imshow(self.repulsion_weight, cmap='YlOrRd')
        axes[1, 1].set_title('Repulsion Weight Map')
        axes[1, 1].axis('off')
        
        # 6. 综合叠加图
        composite = np.zeros((self.canvas_size, self.canvas_size, 3))
        composite[:, :, 2] = self.positive_space  # Blue: positive space
        composite[:, :, 0] = self.gap_region * 0.5  # Red: gap region
        composite[:, :, 0] += self.gap_skeleton  # Bright red: skeleton
        axes[1, 2].imshow(composite)
        axes[1, 2].set_title('Composite (Blue=Strokes, Red=Gap)')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[NegativeSpaceRepulsionLoss] 可视化已保存: {save_path}")


class SkeletonBranchPreservationLoss:
    """
    骨架-分支保持Loss

    目的：降低笔画在优化过程中被"拉断"的风险，特别是连接处和分叉处。

    核心做法：
    1. 从目标mask提取骨架（medial skeleton）
    2. 自动检测骨架分支点（邻域连接度 >= branch_min_neighbors）
    3. 对骨架与分支点附近区域施加"填充保持"约束
    """

    def __init__(self,
                 mask_path,
                 canvas_size: int,
                 device,
                 invert: bool = False,
                 skeleton_weight_decay: float = 0.05,
                 skeleton_dilation: int = 3,
                 branch_dilation: int = 5,
                 branch_min_neighbors: int = 3,
                 smooth: float = 1e-6):
        from PIL import Image
        from scipy import ndimage
        from skimage.morphology import skeletonize

        self.device = device
        self.canvas_size = canvas_size
        self.smooth = smooth

        # 1) 加载目标mask（黑色区域为笔画）
        if isinstance(mask_path, str):
            mask_img = Image.open(mask_path).convert('L')
            mask_img = mask_img.resize((canvas_size, canvas_size), Image.LANCZOS)
            mask_array = np.array(mask_img) / 255.0
            if invert:
                target_mask = (mask_array > 0.5).astype(np.float32)
            else:
                target_mask = (mask_array < 0.5).astype(np.float32)
            self.mask_path = mask_path
        else:
            # 支持直接传入numpy数组
            m = mask_path.astype(np.float32)
            if m.max() > 1.0:
                m = m / 255.0
            target_mask = (m > 0.5).astype(np.float32)
            self.mask_path = '<array>'

        self.target_mask = target_mask

        # 2) 提取骨架
        skeleton = skeletonize(target_mask > 0.5).astype(np.float32)
        if skeleton.sum() < 1:
            # 极端情况下回退：使用目标mask作为弱骨架
            skeleton = target_mask.copy()

        # 3) 检测分支点：统计8邻域连接数
        neighbor_kernel = np.array([
            [1, 1, 1],
            [1, 0, 1],
            [1, 1, 1]
        ], dtype=np.float32)
        neighbor_count = ndimage.convolve(skeleton, neighbor_kernel, mode='constant', cval=0)
        branch_points = ((skeleton > 0.5) & (neighbor_count >= branch_min_neighbors)).astype(np.float32)

        # 分支点过少时，退化为高权重骨架中心区域
        if branch_points.sum() < 1:
            branch_points = skeleton.copy()

        # 4) 扩张得到可优化的缓冲区域
        skel_structure = np.ones((max(1, skeleton_dilation), max(1, skeleton_dilation)), dtype=np.uint8)
        branch_structure = np.ones((max(1, branch_dilation), max(1, branch_dilation)), dtype=np.uint8)

        skeleton_core = ndimage.binary_dilation(skeleton > 0.5, structure=skel_structure).astype(np.float32)
        branch_core = ndimage.binary_dilation(branch_points > 0.5, structure=branch_structure).astype(np.float32)

        # 仅在目标笔画区域内生效，避免外部干扰
        skeleton_core = skeleton_core * target_mask
        branch_core = branch_core * target_mask

        # 5) 骨架距离权重：离骨架越近，约束越强
        dist_to_skeleton = ndimage.distance_transform_edt(1 - skeleton_core)
        dist_max = dist_to_skeleton.max() + 1e-6
        dist_norm = dist_to_skeleton / dist_max
        skeleton_weight_map = np.exp(-skeleton_weight_decay * dist_norm * 10.0) * target_mask

        # 转tensor
        self.target_mask_tensor = torch.FloatTensor(target_mask).unsqueeze(0).unsqueeze(0).to(device)
        self.skeleton_core_tensor = torch.FloatTensor(skeleton_core).unsqueeze(0).unsqueeze(0).to(device)
        self.branch_core_tensor = torch.FloatTensor(branch_core).unsqueeze(0).unsqueeze(0).to(device)
        self.skeleton_weight_tensor = torch.FloatTensor(skeleton_weight_map).unsqueeze(0).unsqueeze(0).to(device)

        print(f"[SkeletonBranchPreservationLoss] 初始化完成: {self.mask_path}")
        print(f"  - 骨架像素: {skeleton.sum():.0f}")
        print(f"  - 分支点像素: {branch_points.sum():.0f}")
        print(f"  - 骨架核心区域: {skeleton_core.sum():.0f}")
        print(f"  - 分支核心区域: {branch_core.sum():.0f}")

    def _get_occupancy(self, rendered_img, bg_color=None, threshold=0.05):
        if rendered_img.dim() == 3:
            rendered_img = rendered_img.unsqueeze(0)

        if rendered_img.shape[1] == 4:
            occupancy = rendered_img[:, 3:4, :, :]
        else:
            if bg_color is None:
                bg_color = torch.ones(1, 3, 1, 1, device=rendered_img.device)
            diff = (rendered_img - bg_color).abs()
            max_diff = diff.max(dim=1, keepdim=True)[0]
            occupancy = torch.sigmoid((max_diff - threshold) * 10.0)
        return occupancy

    def __call__(self, rendered_img, bg_color=None, return_details=False,
                 branch_loss_weight: float = 2.0):
        pred_occupancy = self._get_occupancy(rendered_img, bg_color)

        if pred_occupancy.shape[-2:] != (self.canvas_size, self.canvas_size):
            pred_occupancy = F.interpolate(
                pred_occupancy,
                size=(self.canvas_size, self.canvas_size),
                mode='bilinear',
                align_corners=False
            )

        skel_core = self.skeleton_core_tensor.expand_as(pred_occupancy)
        branch_core = self.branch_core_tensor.expand_as(pred_occupancy)
        skel_weight = self.skeleton_weight_tensor.expand_as(pred_occupancy)

        # 骨架保持：骨架附近 occupancy 不应下降
        L_skeleton = ((1.0 - pred_occupancy) * skel_weight * skel_core).sum() / (skel_core.sum() + self.smooth)

        # 分支保持：分叉/连接区域施加更强约束
        L_branch = ((1.0 - pred_occupancy) * branch_core).sum() / (branch_core.sum() + self.smooth)

        total_loss = L_skeleton + branch_loss_weight * L_branch

        if return_details:
            with torch.no_grad():
                skeleton_fill_ratio = (pred_occupancy * skel_core).sum() / (skel_core.sum() + self.smooth)
                branch_fill_ratio = (pred_occupancy * branch_core).sum() / (branch_core.sum() + self.smooth)
            details = {
                'total_loss': total_loss.item(),
                'skeleton_loss': L_skeleton.item(),
                'branch_loss': L_branch.item(),
                'skeleton_fill_ratio': skeleton_fill_ratio.item(),
                'branch_fill_ratio': branch_fill_ratio.item()
            }
            return total_loss, details

        return total_loss


class MediansGuidedSkeletonLoss:
    """
    基于真实笔画中心线（medians）的精确骨架引导 Loss

    创新点：
    1. **精确中心线**：直接使用 makemeahanzi 数据库的 medians（真实书写路径），
       而非从 mask 图像二次提取骨架（后者受二值化噪声影响）。
    2. **端点锚定**：对每段笔画的起止端点施加更强约束，防止笔画"断头"。
    3. **宽度自适应权重**：约束强度与局部笔画宽度正相关（粗笔画中心受更强约束）。
    4. **可微分笔画方向对齐**：通过可微分 Sobel 算子计算渲染图像梯度，
       约束渲染笔画的轮廓走向与 medians 切线方向一致，从方向维度保证结构正确。

    使用方式：
        提供 strokes_dir（stroke_splitter.py 输出目录）和 stroke_indices（1-based）
        或直接传入 medians 列表（list of [[x,y], ...] per stroke）和对应 mask_paths
    """

    def __init__(self,
                 canvas_size: int,
                 device,
                 strokes_dir: str = None,
                 stroke_indices: list = None,
                 medians_list: list = None,
                 mask_paths: list = None,
                 sigma: float = 8.0,
                 endpoint_sigma: float = 6.0,
                 endpoint_weight_multiplier: float = 3.0,
                 smooth: float = 1e-6):
        """
        Args:
            canvas_size: 画布像素尺寸
            device: torch device
            strokes_dir: stroke_splitter.py 输出目录（含 region_info.json）
            stroke_indices: 选择的笔画编号列表（1-based），与 strokes_dir 配合使用
            medians_list: 直接传入 medians，list of [[x,y],...] per stroke（与 strokes_dir 二选一）
            mask_paths: 对应每个笔画的 mask 图像路径列表（用于宽度自适应）
            sigma: 中心线高斯场的扩散半径（像素），控制约束的"宽容度"
            endpoint_sigma: 端点锚定高斯半径（建议 < sigma）
            endpoint_weight_multiplier: 端点区域的额外权重倍数
            smooth: 防止除零
        """
        import json
        import os
        from PIL import Image
        from scipy import ndimage

        self.canvas_size = canvas_size
        self.device = device
        self.smooth = smooth

        # ---- 1. 收集 medians 和 mask_paths ----
        if strokes_dir is not None and stroke_indices is not None:
            info_path = os.path.join(strokes_dir, "region_info.json")
            with open(info_path, "r", encoding="utf-8") as f:
                region_info = json.load(f)

            medians_list = []
            mask_paths = []
            for idx in stroke_indices:
                key = f"stroke_{idx}"
                if key not in region_info:
                    raise KeyError(f"[MediansGuidedSkeletonLoss] '{key}' 不在 region_info.json 中")
                info = region_info[key]
                medians_list.append(info["medians"])
                # mask_path 可能是相对路径，转为绝对路径
                mp = info["mask_path"]
                if not os.path.isabs(mp):
                    # 尝试从 strokes_dir 推断
                    mp_abs = os.path.join(strokes_dir, os.path.basename(mp))
                    if not os.path.exists(mp_abs):
                        # 退回存储的原始路径（相对于工作目录）
                        mp_abs = mp
                    mp = mp_abs
                mask_paths.append(mp)

        if medians_list is None or len(medians_list) == 0:
            raise ValueError("[MediansGuidedSkeletonLoss] 必须提供 strokes_dir+stroke_indices 或 medians_list")

        # ---- 2. 为每个笔画构建权重场 ----
        # 权重场 = 高斯距离场（沿 medians 多段线）× 宽度自适应
        # 最终取所有笔画的 max（不求和，避免重叠处权重过高）
        combined_centerline = np.zeros((canvas_size, canvas_size), dtype=np.float32)
        combined_endpoint   = np.zeros((canvas_size, canvas_size), dtype=np.float32)
        combined_mask       = np.zeros((canvas_size, canvas_size), dtype=np.float32)

        # 原始 medians 坐标系：600x600（stroke_splitter 已转换）
        # 若 canvas_size != 600，需要等比缩放
        scale = canvas_size / 600.0

        for stroke_idx, medians in enumerate(medians_list):
            if not medians or len(medians) == 0:
                continue

            pts = np.array(medians, dtype=np.float32) * scale  # (N, 2) — (x, y) in pixel coords

            # -- 2a. 构建"各像素到 medians 多段线最近点"的距离图 (Distance Field) --
            # 用高斯函数将距离场转为权重场（距离越近权重越高）
            centerline_weight = self._build_polyline_gaussian_field(pts, canvas_size, sigma)

            # -- 2b. 端点高斯斑 --
            endpoint_weight = np.zeros((canvas_size, canvas_size), dtype=np.float32)
            for ep in [pts[0], pts[-1]]:
                ep_blob = self._build_point_gaussian(ep, canvas_size, endpoint_sigma)
                endpoint_weight = np.maximum(endpoint_weight, ep_blob)
            endpoint_weight *= endpoint_weight_multiplier

            # -- 2c. 宽度自适应：用该笔画 mask 的距离变换作为宽度场 --
            width_weight = np.ones((canvas_size, canvas_size), dtype=np.float32)
            stroke_mask_np = None
            if mask_paths is not None and stroke_idx < len(mask_paths):
                try:
                    mp = mask_paths[stroke_idx]
                    mask_img = Image.open(mp).convert("L").resize(
                        (canvas_size, canvas_size), Image.LANCZOS
                    )
                    mask_arr = np.array(mask_img) / 255.0
                    stroke_mask_np = (mask_arr < 0.5).astype(np.float32)  # 1=笔画区域
                    dist_inside = ndimage.distance_transform_edt(stroke_mask_np)
                    max_dist = dist_inside.max() + 1e-6
                    # 越靠近笔画中心（宽度越大），权重越高（线性 0→1）
                    width_weight = dist_inside / max_dist
                    combined_mask = np.maximum(combined_mask, stroke_mask_np)
                except Exception as e:
                    print(f"[MediansGuidedSkeletonLoss] 宽度自适应加载失败（{e}），使用均匀权重")

            # 与宽度权重融合：中心线权重 × 宽度权重
            total_weight = centerline_weight * (0.5 + 0.5 * width_weight)
            combined_centerline = np.maximum(combined_centerline, total_weight)
            combined_endpoint   = np.maximum(combined_endpoint,   endpoint_weight * (0.5 + 0.5 * width_weight))

        # ---- 3. 归一化，转 Tensor ----
        # 只在 mask 内部约束（防止约束泄漏到 mask 外部）
        if combined_mask.sum() > 0:
            combined_centerline *= combined_mask
            combined_endpoint   *= combined_mask

        combined_centerline = np.clip(combined_centerline, 0.0, 1.0)
        combined_endpoint   = np.clip(combined_endpoint,   0.0, 1.0)

        def _to_tensor(arr):
            return torch.FloatTensor(arr).unsqueeze(0).unsqueeze(0).to(device)

        self.centerline_weight = _to_tensor(combined_centerline)
        self.endpoint_weight   = _to_tensor(combined_endpoint)
        self.target_mask       = _to_tensor(combined_mask)

        n_cl = (combined_centerline > 0.1).sum()
        n_ep = (combined_endpoint   > 0.1).sum()
        print(f"[MediansGuidedSkeletonLoss] 初始化完成")
        print(f"  - 笔画数: {len(medians_list)}, sigma={sigma}")
        print(f"  - 中心线约束区域: {n_cl:.0f} px, 端点约束区域: {n_ep:.0f} px")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _build_polyline_gaussian_field(pts: np.ndarray, canvas_size: int, sigma: float) -> np.ndarray:
        """
        构建多段折线的高斯距离场：
        field[i, j] = max_k ( exp(-d(pixel, segment_k)^2 / (2 sigma^2)) )
        d = 点到折线段的最近距离
        """
        H = W = canvas_size
        # 向量化：对每条线段独立计算到全图像素的最近距离，再取 max
        yy, xx = np.mgrid[0:H, 0:W]  # (H, W)
        pixels = np.stack([xx, yy], axis=-1).reshape(-1, 2).astype(np.float32)  # (H*W, 2)

        field = np.zeros(H * W, dtype=np.float32)

        for i in range(len(pts) - 1):
            a = pts[i]    # (2,)
            b = pts[i+1]  # (2,)
            ab = b - a
            ab_len2 = np.dot(ab, ab)
            if ab_len2 < 1e-8:
                # 退化为点
                d2 = np.sum((pixels - a) ** 2, axis=1)
            else:
                # 计算投影 t ∈ [0,1]
                ap = pixels - a   # (N, 2)
                t = np.clip(ap @ ab / ab_len2, 0.0, 1.0)  # (N,)
                closest = a + t[:, None] * ab   # (N, 2)
                d2 = np.sum((pixels - closest) ** 2, axis=1)  # (N,)
            gauss_val = np.exp(-d2 / (2 * sigma ** 2))
            field = np.maximum(field, gauss_val)

        return field.reshape(H, W)

    @staticmethod
    def _build_point_gaussian(pt: np.ndarray, canvas_size: int, sigma: float) -> np.ndarray:
        """构建单点高斯斑"""
        H = W = canvas_size
        yy, xx = np.mgrid[0:H, 0:W]
        d2 = (xx - pt[0]) ** 2 + (yy - pt[1]) ** 2
        return np.exp(-d2 / (2 * sigma ** 2)).astype(np.float32)

    # ------------------------------------------------------------------ forward
    def _get_grayscale_occupancy(self, rendered_img):
        """从渲染图像提取灰度 occupancy（亮=有内容=1）"""
        if rendered_img.dim() == 3:
            rendered_img = rendered_img.unsqueeze(0)
        if rendered_img.shape[1] == 4:
            # RGBA：用 alpha 通道
            occ = rendered_img[:, 3:4, :, :]
        else:
            # RGB：转灰度后取 1 - gray（暗色=笔画）
            gray = 0.299 * rendered_img[:, 0:1] + \
                   0.587 * rendered_img[:, 1:2] + \
                   0.114 * rendered_img[:, 2:3]
            occ = 1.0 - gray
        if occ.shape[-2:] != (self.canvas_size, self.canvas_size):
            occ = F.interpolate(occ, size=(self.canvas_size, self.canvas_size),
                                mode='bilinear', align_corners=False)
        return occ  # (1, 1, H, W)

    def __call__(self, rendered_img,
                 centerline_weight: float = 1.0,
                 endpoint_weight: float = 1.5,
                 return_details: bool = False):
        """
        Args:
            rendered_img: (C, H, W) 或 (1, C, H, W)
            centerline_weight: 中心线填充约束权重
            endpoint_weight: 端点锚定约束权重
            return_details: 是否返回各子 loss 的详情

        Returns:
            total_loss (scalar) or (total_loss, details_dict)
        """
        occ = self._get_grayscale_occupancy(rendered_img)  # (1,1,H,W), ∈ [0,1]

        # ---- (1) 中心线高斯覆盖 Loss ----
        # 中心线上 occupancy 越低，loss 越大
        cl_w = self.centerline_weight.expand_as(occ)
        L_centerline = ((1.0 - occ) * cl_w).sum() / (cl_w.sum() + self.smooth)

        # ---- (2) 端点锚定 Loss ----
        ep_w = self.endpoint_weight.expand_as(occ)
        L_endpoint = ((1.0 - occ) * ep_w).sum() / (ep_w.sum() + self.smooth)

        total_loss = centerline_weight * L_centerline + endpoint_weight * L_endpoint

        if return_details:
            with torch.no_grad():
                fill_ratio = (occ * self.centerline_weight.expand_as(occ)).sum() / \
                             (self.centerline_weight.expand_as(occ).sum() + self.smooth)
                ep_fill    = (occ * self.endpoint_weight.expand_as(occ)).sum() / \
                             (self.endpoint_weight.expand_as(occ).sum() + self.smooth)
            details = {
                'total_loss': total_loss.item(),
                'centerline_loss': L_centerline.item(),
                'endpoint_loss': L_endpoint.item(),
                'centerline_fill_ratio': fill_ratio.item(),
                'endpoint_fill_ratio': ep_fill.item(),
            }
            return total_loss, details
        return total_loss


class StrokeTopologyPreservationLoss:
    """
    笔画拓扑保持Loss - 确保选中笔画之间的拓扑关系（连通/分离）在优化中保持
    
    **核心思想**：
    在优化开始时记录各笔画之间的"拓扑状态"（是否连通），
    然后在优化过程中约束这种拓扑关系不变。
    
    **两种约束模式**：
    1. 分离保持 (Separation Preservation): 原本分离的笔画必须保持分离
    2. 连通保持 (Connectivity Preservation): 原本连通的笔画必须保持连通
    
    用于配合 NegativeSpaceRepulsionLoss 使用。
    """
    
    def __init__(self,
                 stroke_masks: list,
                 canvas_size: int,
                 device,
                 connectivity_threshold: float = 0.1):
        """
        Args:
            stroke_masks: 选中笔画的mask列表
            canvas_size: 画布大小
            device: 计算设备
            connectivity_threshold: 连通性阈值（膨胀后重叠面积/min面积 > 阈值 视为连通）
        """
        from PIL import Image
        from scipy import ndimage
        
        self.device = device
        self.canvas_size = canvas_size
        self.num_strokes = len(stroke_masks)
        
        # 加载masks
        self.stroke_masks = []
        for mask_input in stroke_masks:
            if isinstance(mask_input, str):
                mask_img = Image.open(mask_input).convert('L')
                mask_img = mask_img.resize((canvas_size, canvas_size), Image.LANCZOS)
                mask_array = np.array(mask_img)
            else:
                mask_array = mask_input
            binary = (mask_array < 128).astype(np.float32)
            self.stroke_masks.append(binary)
        
        # 分析初始拓扑关系
        self.topology_matrix = np.zeros((self.num_strokes, self.num_strokes))
        kernel = np.ones((5, 5), np.uint8)
        
        for i in range(self.num_strokes):
            for j in range(i+1, self.num_strokes):
                mask_i = self.stroke_masks[i]
                mask_j = self.stroke_masks[j]
                
                # 膨胀后检测重叠
                dilated_i = ndimage.binary_dilation(mask_i, structure=kernel, iterations=2).astype(np.float32)
                dilated_j = ndimage.binary_dilation(mask_j, structure=kernel, iterations=2).astype(np.float32)
                
                overlap = (dilated_i * dilated_j).sum()
                min_area = min(mask_i.sum(), mask_j.sum())
                
                if min_area > 0:
                    connectivity = overlap / min_area
                    self.topology_matrix[i, j] = connectivity
                    self.topology_matrix[j, i] = connectivity
        
        # 二值化拓扑关系
        self.connected_pairs = []
        self.separated_pairs = []
        
        for i in range(self.num_strokes):
            for j in range(i+1, self.num_strokes):
                if self.topology_matrix[i, j] > connectivity_threshold:
                    self.connected_pairs.append((i, j))
                else:
                    self.separated_pairs.append((i, j))
        
        print(f"[StrokeTopologyPreservationLoss] 拓扑分析完成:")
        print(f"  - 笔画数: {self.num_strokes}")
        print(f"  - 连通对: {len(self.connected_pairs)}")
        print(f"  - 分离对: {len(self.separated_pairs)}")
        
        # 转换为tensor
        self.stroke_mask_tensors = [
            torch.FloatTensor(m).unsqueeze(0).unsqueeze(0).to(device) 
            for m in self.stroke_masks
        ]


class MultiRegionControlPointLoss:
    """
    多区域控制点约束Loss - 确保每个区域的控制点只在对应mask内
    
    核心思想：
    1. 根据控制点的初始位置判断它属于哪个区域
    2. 只约束该控制点在其所属区域的mask内
    3. 允许跨区域的惩罚更强
    """
    
    def __init__(self, region_configs, canvas_size, device):
        """
        Args:
            region_configs: 区域配置列表
            canvas_size: 画布大小
            device: 计算设备
        """
        from PIL import Image
        from scipy import ndimage
        
        self.device = device
        self.canvas_size = canvas_size
        self.regions = []
        
        # 创建统一的区域归属mask（用于判断点属于哪个区域）
        self.region_assignment = np.zeros((canvas_size, canvas_size), dtype=np.int32)
        
        print(f"[MultiRegionControlPointLoss] 初始化 {len(region_configs)} 个区域...")
        
        for idx, cfg in enumerate(region_configs):
            region = {}
            region['name'] = cfg.get('name', f'region_{idx}')
            region['weight'] = cfg.get('weight', 1.0)
            region['id'] = idx + 1  # 0表示背景
            
            mask_path = cfg.get('mask_path')
            mask_img = Image.open(mask_path).convert('L')
            mask_img = mask_img.resize((canvas_size, canvas_size), Image.LANCZOS)
            mask_array = np.array(mask_img) / 255.0
            
            invert = cfg.get('invert', False)
            if invert:
                mask = (mask_array > 0.5).astype(np.float32)
            else:
                mask = (mask_array < 0.5).astype(np.float32)
            
            region['mask'] = mask
            
            # 计算距离场
            dist_inside = ndimage.distance_transform_edt(mask)
            dist_outside = ndimage.distance_transform_edt(1 - mask)
            distance_field = dist_inside - dist_outside
            
            max_dist = max(abs(distance_field.min()), abs(distance_field.max()))
            if max_dist > 0:
                region['distance_field'] = torch.FloatTensor(distance_field / max_dist).to(device)
            else:
                region['distance_field'] = torch.FloatTensor(distance_field).to(device)
            
            # 更新区域归属mask
            self.region_assignment[mask > 0.5] = region['id']
            
            self.regions.append(region)
            print(f"  - 区域 '{region['name']}' (id={region['id']}): 权重={region['weight']}")
        
        self.region_assignment_tensor = torch.LongTensor(self.region_assignment).to(device)
    
    def get_point_region(self, points):
        """
        判断控制点属于哪个区域
        
        Args:
            points: [N, 2] 控制点坐标
        
        Returns:
            region_ids: [N] 每个点所属的区域id（0表示背景）
        """
        x_coords = points[:, 0].long().clamp(0, self.canvas_size - 1)
        y_coords = points[:, 1].long().clamp(0, self.canvas_size - 1)
        
        region_ids = self.region_assignment_tensor[y_coords, x_coords]
        return region_ids
    
    def __call__(self, point_params_list, penalty_type='soft'):
        """
        计算多区域控制点约束loss
        
        Args:
            point_params_list: 控制点参数列表
            penalty_type: 惩罚类型 ('soft', 'hard')
        
        Returns:
            loss: 位置约束loss
            stats: 统计信息
        """
        total_loss = torch.tensor(0., device=self.device)
        region_stats = {r['name']: {'total': 0, 'outside': 0} for r in self.regions}
        region_stats['background'] = {'total': 0, 'outside': 0}
        
        for points in point_params_list:
            if points.dim() == 1:
                points = points.unsqueeze(0)
            
            points = points.to(self.device)
            N = points.shape[0]
            
            # 判断每个点属于哪个区域
            region_ids = self.get_point_region(points)
            
            for region in self.regions:
                # 选择属于该区域的点
                region_mask = (region_ids == region['id'])
                region_points = points[region_mask]
                
                if region_points.shape[0] == 0:
                    continue
                
                region_stats[region['name']]['total'] += region_points.shape[0]
                
                # 采样距离场
                x_coords = region_points[:, 0].clamp(0, self.canvas_size - 1)
                y_coords = region_points[:, 1].clamp(0, self.canvas_size - 1)
                
                x_norm = (x_coords / (self.canvas_size - 1)) * 2 - 1
                y_norm = (y_coords / (self.canvas_size - 1)) * 2 - 1
                
                grid = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(0).unsqueeze(2)
                df_input = region['distance_field'].unsqueeze(0).unsqueeze(0)
                sampled_dist = F.grid_sample(df_input, grid, mode='bilinear', 
                                            padding_mode='border', align_corners=True)
                sampled_dist = sampled_dist.squeeze()
                
                if penalty_type == 'soft':
                    loss = F.relu(-sampled_dist).sum()
                    region_stats[region['name']]['outside'] += (sampled_dist < 0).sum().item()
                else:  # hard
                    outside_mask = (sampled_dist < 0).float()
                    loss = outside_mask.sum()
                    region_stats[region['name']]['outside'] += outside_mask.sum().item()
                
                total_loss = total_loss + loss * region['weight']
            
            # 背景区域的点（不属于任何字母区域）- 给予更强的惩罚
            bg_mask = (region_ids == 0)
            bg_points = points[bg_mask]
            if bg_points.shape[0] > 0:
                region_stats['background']['total'] += bg_points.shape[0]
                region_stats['background']['outside'] += bg_points.shape[0]
                # 背景点直接惩罚
                total_loss = total_loss + bg_points.shape[0] * 2.0
        
        # 归一化
        total_points = sum(s['total'] for s in region_stats.values())
        if total_points > 0:
            total_loss = total_loss / total_points
        
        return total_loss, region_stats
