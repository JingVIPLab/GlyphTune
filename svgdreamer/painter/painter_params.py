# -*- coding: utf-8 -*-
# Copyright (c) XiMing Xing. All rights reserved.
# Author: XiMing Xing
# Description:
import math
import copy
import random
import pathlib
from typing import Dict

from shapely.geometry.polygon import Polygon
import omegaconf
import cv2
import numpy as np
import pydiffvg
import torch
from torch.optim.lr_scheduler import LambdaLR

from svgdreamer.diffvg_warp import DiffVGState
from svgdreamer.libs import get_optimizer
from svgdreamer.utils import AnyPath


class Painter(DiffVGState):

    def __init__(
            self,
            diffvg_cfg: omegaconf.DictConfig,
            style: str,
            num_segments: int,
            segment_init: str,
            radius: int = 20,
            canvas_size: int = 600,
            n_grid: int = 32,
            trainable_bg: bool = False,
            stroke_width: int = 3,
            path_svg=None,
            device=None,
            is_closed: bool = None,  # 新增：是否使用闭合曲线，None表示根据style自动决定
            imgpath=None,  # 新增：mask图像路径，用于从mask内均匀采样初始点
    ):
        super().__init__(device, print_timing=diffvg_cfg.print_timing,
                         canvas_width=canvas_size, canvas_height=canvas_size)

        self.style = style

        self.num_segments = num_segments
        self.segment_init = segment_init
        self.radius = radius

        """pixelart params"""
        self.n_grid = n_grid  # divide the canvas into n grids
        self.pixel_per_grid = self.canvas_width // self.n_grid
        """sketch params"""
        self.stroke_width = stroke_width
        """iconography params"""
        self.color_ref = None
        
        # 新增：is_closed参数，允许ink使用闭合曲线
        # None表示自动：iconography/pixelart/low-poly为True，其他为False
        if is_closed is None:
            self.is_closed = self.style in ['iconography', 'pixelart', 'low-poly']
        else:
            self.is_closed = is_closed

        self.path_svg = path_svg
        self.optimize_flag = []

        self.strokes_counter = 0  # counts the number of calls to "get_path"
        
        # 新增：mask图像路径
        self.imgpath = imgpath

        # Background color
        self.para_bg = torch.tensor([1., 1., 1.], requires_grad=trainable_bg, device=self.device)

        self.target_img = None
        self.pos_init_method = None

    def component_wise_path_init(self, gt, pred, init_type: str = 'sparse', 
                                   mask_path: str = None, mask_invert: bool = False,
                                   mask_sample_method: str = 'uniform', mask_edge_weight: float = 0.0,
                                   region_info_path: str = None,
                                   hierarchical_skeleton_ratio: float = 0.65,
                                   hierarchical_body_ratio: float = 0.35,
                                   topology_character: str = None,
                                   topology_stroke_indices: list = None,
                                   topology_max_segments: int = None,
                                   topology_hanzi_data_path: str = None):
        """
        初始化路径控制点位置。
        
        Args:
            gt: 目标图像
            pred: 当前渲染结果
            init_type: 初始化类型
                - 'random': 随机初始化
                - 'sparse': 基于误差的稀疏采样
                - 'naive': 在误差最大处采样
                - 'mask': 基于掩码形状约束采样
                - 'hierarchical': 分层渐进初始化（骨架+主体）
            mask_path: 掩码图像路径（init_type='mask'或'hierarchical'时使用）
            mask_invert: 是否反转掩码
            mask_sample_method: 掩码采样方法 ('uniform', 'edge', 'center', 'grid')
            mask_edge_weight: 边缘采样权重
            region_info_path: region_info.json路径（init_type='hierarchical'时使用，包含medians）
            hierarchical_skeleton_ratio: 分层初始化骨架层比例
            hierarchical_body_ratio: 分层初始化主体层比例
        """
        # set target image
        self.target_img = gt

        if init_type == 'random':
            self.pos_init_method = RandomCoordInit(self.canvas_height, self.canvas_width)
        elif init_type == 'sparse':
            # when initialized for the first time, the render result is None
            if pred is None:
                pred = self.para_bg.view(1, -1, 1, 1).repeat(1, 1, self.canvas_height, self.canvas_width)
            # then pred is the render result
            self.pos_init_method = SparseCoordInit(pred, gt)
        elif init_type == 'naive':
            if pred is None:
                pred = self.para_bg.view(1, -1, 1, 1).repeat(1, 1, self.canvas_height, self.canvas_width)
            self.pos_init_method = NaiveCoordInit(pred, gt)
        elif init_type == 'mask':
            # 基于掩码的形状约束初始化
            if mask_path is None:
                raise ValueError("使用 'mask' 初始化类型时必须提供 mask_path 参数！")
            self.pos_init_method = MaskCoordInit(
                mask_path=mask_path,
                canvas_width=self.canvas_width,
                canvas_height=self.canvas_height,
                invert=mask_invert,
                sample_method=mask_sample_method,
                edge_weight=mask_edge_weight
            )
        elif init_type == 'hierarchical':
            # 分层渐进初始化（骨架层+主体层）
            if mask_path is None:
                raise ValueError("使用 'hierarchical' 初始化类型时必须提供 mask_path 参数！")
            from svgdreamer.painter.innovative_init import HierarchicalProgressiveInit
            self.pos_init_method = HierarchicalProgressiveInit(
                mask_path=mask_path,
                canvas_width=self.canvas_width,
                canvas_height=self.canvas_height,
                region_info_path=region_info_path,
                skeleton_ratio=hierarchical_skeleton_ratio,
                body_ratio=hierarchical_body_ratio,
                invert=mask_invert
            )
        elif init_type == 'topology':
            # SVG拓扑初始化：从makemeahanzi直接解析笔画路径作为贝塞尔曲线初始化
            from svgdreamer.painter.svg_topology_init import TopologyCoordInit
            self.pos_init_method = TopologyCoordInit(
                character=topology_character,
                stroke_indices=topology_stroke_indices,
                canvas_size=self.canvas_width,
                max_segments_per_stroke=topology_max_segments,
                hanzi_data_path=topology_hanzi_data_path
            )
        else:
            raise NotImplementedError(f"'{init_type}' is not support.")

    def init_image(self, num_paths=0):
        if self.style in ['pixelart', 'low-poly']:  # update path definition
            num_paths = self.n_grid

        num_paths_exists = 0
        if self.path_svg is not None and pathlib.Path(self.path_svg).exists():
            print(f"-> init svg from `{self.path_svg}` ...")

            self.canvas_width, self.canvas_height, self.shapes, self.shape_groups = self.load_svg(self.path_svg)
            # if you want to add more strokes to existing ones and optimize on all of them
            num_paths_exists = len(self.shapes)

        for i in range(num_paths_exists, num_paths):
            if self.style == 'iconography':
                path = self.get_path()
                self.shapes.append(path)

                wref, href = self.color_ref
                wref = max(0, min(int(wref), self.canvas_width - 1))
                href = max(0, min(int(href), self.canvas_height - 1))
                fill_color_init = list(self.target_img[0, :, href, wref]) + [1.]
                path_group = pydiffvg.ShapeGroup(
                    shape_ids=torch.tensor([self.strokes_counter - 1]),
                    fill_color=torch.FloatTensor(fill_color_init),
                    stroke_color=None
                )
                self.shape_groups.append(path_group)

            elif self.style in ['pixelart', 'low-poly']:
                for j in range(num_paths):
                    path = self.get_path(coord=[i, j])
                    self.shapes.append(path)

                    fill_color_init = torch.FloatTensor(np.random.uniform(size=[4]))
                    fill_color_init[-1] = 1.0
                    path_group = pydiffvg.ShapeGroup(
                        shape_ids=torch.LongTensor([i * num_paths + j]),
                        fill_color=fill_color_init,
                        stroke_color=None,
                    )
                    self.shape_groups.append(path_group)

            elif self.style in ['sketch', 'ink']:
                path = self.get_path()
                self.shapes.append(path)

                stroke_color_init = [0.0, 0.0, 0.0] + [random.random()]
                stroke_color_init = torch.FloatTensor(stroke_color_init)

                path_group = pydiffvg.ShapeGroup(
                    shape_ids=torch.tensor([len(self.shapes) - 1]),
                    fill_color=None,
                    stroke_color=stroke_color_init
                )
                self.shape_groups.append(path_group)

            elif self.style in ['painting']:
                path = self.get_path()
                self.shapes.append(path)

                if self.color_ref is None:
                    stroke_color_val = np.random.uniform(size=[4])
                    stroke_color_val[-1] = 1.0
                    stroke_color_init = torch.FloatTensor(stroke_color_val)
                else:
                    wref, href = self.color_ref
                    wref = max(0, min(int(wref), self.canvas_width - 1))
                    href = max(0, min(int(href), self.canvas_height - 1))
                    stroke_color_init = list(self.target_img[0, :, href, wref]) + [1.]
                    stroke_color_init = torch.FloatTensor(stroke_color_init)

                path_group = pydiffvg.ShapeGroup(
                    shape_ids=torch.tensor([len(self.shapes) - 1]),
                    fill_color=None,
                    stroke_color=stroke_color_init
                )
                self.shape_groups.append(path_group)

        self.optimize_flag = [True for i in range(len(self.shapes))]

        img = self.get_image()
        return img

    def get_image(self, step: int = 0):
        img = self.render_warp(step)
        img = img[:, :, 3:4] * img[:, :, :3] + self.para_bg * (1 - img[:, :, 3:4])
        img = img.unsqueeze(0)  # convert img from HWC to NCHW
        img = img.permute(0, 3, 1, 2).to(self.device)  # NHWC -> NCHW
        return img

    def get_path(self, coord=None):
        num_segments = self.num_segments

        # === SVG拓扑初始化：直接从makemeahanzi路径创建pydiffvg.Path ===
        from svgdreamer.painter.svg_topology_init import TopologyCoordInit
        if isinstance(self.pos_init_method, TopologyCoordInit) and self.pos_init_method.has_more():
            ncp, pts, center = self.pos_init_method.get_topology_path()
            self.color_ref = list(center)
            
            if self.style == 'iconography':
                path = pydiffvg.Path(
                    num_control_points=ncp,
                    points=pts,
                    stroke_width=torch.tensor(0.0),
                    is_closed=True
                )
            else:
                path = pydiffvg.Path(
                    num_control_points=ncp,
                    points=pts,
                    stroke_width=torch.tensor(float(self.stroke_width)),
                    is_closed=True
                )
            self.strokes_counter += 1
            return path

        points = []
        if self.style == 'iconography' or (self.style in ['ink', 'sketch', 'painting'] and self.is_closed):
            # iconography或ink/sketch/painting的闭合模式：生成闭合圆形
            # init segment
            if self.segment_init == 'circle':
                num_control_points = [2] * num_segments
                radius = self.radius if self.radius is not None else np.random.uniform(0.5, 1)
                if self.pos_init_method is not None:
                    center = self.pos_init_method()
                else:
                    center = (random.random(), random.random())
                bias = center
                self.color_ref = copy.deepcopy(bias)

                avg_degree = 360 / (num_segments * 3)
                for i in range(0, num_segments * 3):
                    point = (
                        np.cos(np.deg2rad(i * avg_degree)), np.sin(np.deg2rad(i * avg_degree))
                    )
                    points.append(point)

                points = torch.FloatTensor(points) * radius + torch.FloatTensor(bias).unsqueeze(dim=0)
            elif self.segment_init == 'random':
                num_control_points = [2] * num_segments
                p0 = self.pos_init_method()
                self.color_ref = copy.deepcopy(p0)
                points.append(p0)

                for j in range(num_segments):
                    radius = self.radius
                    p1 = (p0[0] + radius * np.random.uniform(-0.5, 0.5),
                          p0[1] + radius * np.random.uniform(-0.5, 0.5))
                    p2 = (p1[0] + radius * np.random.uniform(-0.5, 0.5),
                          p1[1] + radius * np.random.uniform(-0.5, 0.5))
                    p3 = (p2[0] + radius * np.random.uniform(-0.5, 0.5),
                          p2[1] + radius * np.random.uniform(-0.5, 0.5))
                    points.append(p1)
                    points.append(p2)
                    if j < num_segments - 1:
                        points.append(p3)
                        p0 = p3
                points = torch.FloatTensor(points)
            else:
                raise NotImplementedError(f"{self.segment_init} is not exists.")

            # iconography使用fill（无描边），ink/sketch/painting闭合模式使用stroke（有描边）
            if self.style == 'iconography':
                path = pydiffvg.Path(
                    num_control_points=torch.LongTensor(num_control_points),
                    points=points,
                    stroke_width=torch.tensor(0.0),
                    is_closed=True
                )
            else:
                # ink/sketch/painting闭合模式：闭合曲线+描边
                path = pydiffvg.Path(
                    num_control_points=torch.LongTensor(num_control_points),
                    points=points,
                    stroke_width=torch.tensor(float(self.stroke_width)),
                    is_closed=True
                )

        elif self.style in ['sketch', 'painting', 'ink']:
            # 开放曲线模式（默认）
            num_control_points = torch.zeros(num_segments, dtype=torch.long) + 2
            points = []

            if self.pos_init_method is not None:
                # mask/SIVE 初始化直接给出像素坐标，这里换算成归一化值
                init_xy = self.pos_init_method()
                p0 = [init_xy[0] / self.canvas_width, init_xy[1] / self.canvas_height]
            else:
                p0 = [random.random(), random.random()]
            points.append(p0)

            # select color by first point coordinate
            color_ref = copy.deepcopy(p0)
            color_ref[0] *= self.canvas_width
            color_ref[1] *= self.canvas_height
            self.color_ref = color_ref

            for j in range(num_segments):
                radius = 0.1
                p1 = (p0[0] + radius * (random.random() - 0.5), p0[1] + radius * (random.random() - 0.5))
                p2 = (p1[0] + radius * (random.random() - 0.5), p1[1] + radius * (random.random() - 0.5))
                p3 = (p2[0] + radius * (random.random() - 0.5), p2[1] + radius * (random.random() - 0.5))
                points.append(p1)
                points.append(p2)
                points.append(p3)
                p0 = p3
            points = torch.tensor(points).to(self.device)
            points[:, 0] *= self.canvas_width
            points[:, 1] *= self.canvas_height

            path = pydiffvg.Path(num_control_points=torch.LongTensor(num_control_points),
                                 points=points,
                                 stroke_width=torch.tensor(float(self.stroke_width)),
                                 is_closed=False)

        elif self.style in ['pixelart', 'low-poly']:
            x = coord[0] * self.pixel_per_grid
            y = coord[1] * self.pixel_per_grid
            points = torch.FloatTensor([
                [x, y],
                [x + self.pixel_per_grid, y],
                [x + self.pixel_per_grid, y + self.pixel_per_grid],
                [x, y + self.pixel_per_grid]
            ]).to(self.device)
            path = pydiffvg.Polygon(points=points,
                                    stroke_width=torch.tensor(0.0),
                                    is_closed=True)

        self.strokes_counter += 1
        return path

    def clip_curve_shape(self):
        if self.style in ['sketch', 'ink']:
            for group in self.shape_groups:
                group.stroke_color.data[:3].clamp_(0., 0.)  # to force black stroke
                group.stroke_color.data[-1].clamp_(0., 1.)  # clip alpha
            for path in self.shapes:
                path.stroke_width.data.clamp_(1.0, self.stroke_width)  # clip width
        else:
            for group in self.shape_groups:
                if group.stroke_color is not None:
                    group.stroke_color.data.clamp_(0.0, 1.0)  # clip rgba
                if group.fill_color is not None:
                    group.fill_color.data.clamp_(0.0, 1.0)  # clip rgba

    def reinitialize_paths(self,
                           infos: str,
                           fpath: AnyPath,
                           opacity_threshold: float = 0.01,
                           area_threshold: float = 32):
        """
        reinitialize paths, also known as 'Reinitializing paths' in VectorFusion paper.
        Notes: Since VF is not open source, this is the version I implemented.

        Args:
            infos: log infos
            opacity_threshold: Threshold of opacity.
            area_threshold: Threshold of the closed polygon area.
            fpath: The path to save the reinitialized SVG.
        """
        if self.style not in ['iconography', 'low-poly', 'painting', 'ink']:
            return None, None, None

        def get_keys_below_threshold(my_dict, threshold):
            keys_below_threshold = [key for key, value in my_dict.items() if value < threshold]
            return keys_below_threshold

        select_path_ids_by_opc = []
        select_path_ids_by_area = []
        if self.style in ['iconography', 'low-poly']:
            # re-init by opacity_threshold
            if opacity_threshold != 0 and opacity_threshold is not None:
                opacity_record_ = {group.shape_ids.item(): group.fill_color[-1].item()
                                   for group in self.shape_groups}
                select_path_ids_by_opc = get_keys_below_threshold(opacity_record_, opacity_threshold)

                if len(select_path_ids_by_opc) > 0:
                    # print("-> opacity_record: ", [f"{k}: {v:.3f}" for k, v in opacity_record_.items()])
                    print("select_path_ids_by_opc: ", select_path_ids_by_opc)
                else:
                    stats_np = np.array(list(opacity_record_.values()))
                    print(f"-> opacity_record: min: {stats_np.min()}, mean: {stats_np.mean()}, max: {stats_np.max()}")

            # remove path by area_threshold
            if area_threshold != 0 and area_threshold is not None:
                area_records = [Polygon(shape.points.detach().cpu().numpy()).area for shape in self.shapes]
                for i, shape in enumerate(self.shapes):
                    points_ = shape.points.detach().cpu().numpy()
                    if Polygon(points_).area < area_threshold:
                        select_path_ids_by_area.append(shape.id)

                if len(select_path_ids_by_area) > 0:
                    # print("-> area_records: ", ['%.2f' % i for i in area_records])
                    print("select_path_ids_by_area: ", select_path_ids_by_area)
                else:
                    stats_np = np.array(area_records)
                    print(f"-> area_records: min: {stats_np.min()}, mean: {stats_np.mean()}, max: {stats_np.max()}")

        elif self.style in ['painting', 'ink']:
            # re-init by opacity_threshold
            if opacity_threshold != 0 and opacity_threshold is not None:
                opacity_record_ = {group.shape_ids.item(): group.stroke_color[-1].item()
                                   for group in self.shape_groups}
                select_path_ids_by_opc = get_keys_below_threshold(opacity_record_, opacity_threshold)

                if len(select_path_ids_by_opc) > 0:
                    # print("-> opacity_record: ", [f"{k}: {v:.3f}" for k, v in opacity_record_.items()])
                    print("select_path_ids_by_opc: ", select_path_ids_by_opc)
                else:
                    stats_np = np.array(list(opacity_record_.values()))
                    print(f"-> opacity_record: min: {stats_np.min()}, mean: {stats_np.mean()}, max: {stats_np.max()}")

        # reinitialize paths
        extra_point_params, extra_color_params, extra_width_params = [], [], []
        reinit_union = list(set(select_path_ids_by_opc + select_path_ids_by_area))
        if len(reinit_union) > 0:
            for i, path in enumerate(self.shapes):
                if path.id in reinit_union:
                    coord = [i, i] if self.style == 'low-poly' else None
                    self.shapes[i] = self.get_path(coord=coord)
                    # new point
                    self.shapes[i].id = path.id
                    self.shapes[i].points.requires_grad = True
                    extra_point_params.append(self.shapes[i].points)
                    if self.style in ['painting', 'ink']:
                        self.shapes[i].stroke_width.requires_grad = True
                        extra_width_params.append(self.shapes[i].stroke_width)

            for i, group in enumerate(self.shape_groups):
                shp_ids = group.shape_ids.cpu().numpy().tolist()
                if set(shp_ids).issubset(reinit_union):
                    if self.style in ['iconography', 'low-poly']:
                        fill_color_init = torch.FloatTensor(np.random.uniform(size=[4]))
                        fill_color_init[-1] = 1.0
                        self.shape_groups[i] = pydiffvg.ShapeGroup(
                            shape_ids=torch.tensor(list(shp_ids)),
                            fill_color=fill_color_init,
                            stroke_color=None)
                        # new shape
                        self.shape_groups[i].fill_color.requires_grad = True
                        extra_color_params.append(self.shape_groups[i].fill_color)
                    elif self.style in ['painting']:
                        stroke_color_init = torch.FloatTensor(np.random.uniform(size=[4]))
                        stroke_color_init[-1] = 1.0
                        self.shape_groups[i] = pydiffvg.ShapeGroup(
                            shape_ids=torch.tensor([len(self.shapes) - 1]),
                            fill_color=None,
                            stroke_color=stroke_color_init)
                        # new shape
                        self.shape_groups[i].stroke_color.requires_grad = True
                        extra_color_params.append(self.shape_groups[i].stroke_color)
                    elif self.style in ['ink']:
                        # stroke_color_init = [0.0, 0.0, 0.0] + [random.random()]
                        stroke_color_init = torch.FloatTensor([0.0, 0.0, 0.0, 1.0])
                        self.shape_groups[i] = pydiffvg.ShapeGroup(
                            shape_ids=torch.tensor(shp_ids),
                            fill_color=None,
                            stroke_color=stroke_color_init)

            # save reinit svg
            self.pretty_save_svg(fpath)

        print(f"{'-' * 30} {infos} Reinitializing Paths End {'-' * 30}\n")
        return extra_point_params, extra_color_params, extra_width_params

    def calc_distance_weight(self, loss_weight_keep):
        shapes_forsdf = copy.deepcopy(self.shapes)
        shape_groups_forsdf = copy.deepcopy(self.shape_groups)
        for si in shapes_forsdf:
            si.stroke_width = torch.FloatTensor([0]).to(self.device)
        for sg_idx, sgi in enumerate(shape_groups_forsdf):
            sgi.fill_color = torch.FloatTensor([1, 1, 1, 1]).to(self.device)
            sgi.shape_ids = torch.LongTensor([sg_idx]).to(self.device)

        sargs_forsdf = pydiffvg.RenderFunction.serialize_scene(
            self.canvas_width, self.canvas_height, shapes_forsdf, shape_groups_forsdf
        )
        _render = pydiffvg.RenderFunction.apply
        with torch.no_grad():
            im_forsdf = _render(self.canvas_width,  # width
                                self.canvas_height,  # height
                                2,  # num_samples_x
                                2,  # num_samples_y
                                0,  # seed
                                None,
                                *sargs_forsdf)

        # use alpha channel is a trick to get 0-1 image
        im_forsdf = (im_forsdf[:, :, 3]).detach().cpu().numpy()
        loss_weight = get_sdf(im_forsdf, normalize='to1')
        loss_weight += loss_weight_keep
        loss_weight = np.clip(loss_weight, 0, 1)
        loss_weight = torch.FloatTensor(loss_weight).to(self.device)
        return loss_weight

    def set_point_parameters(self, id_delta=0):
        self.point_vars = []
        for i, path in enumerate(self.shapes):
            path.id = i + id_delta  # set point id
            path.points.requires_grad = True
            self.point_vars.append(path.points)

    def get_point_parameters(self):
        return self.point_vars

    def set_color_parameters(self):
        self.color_vars = []
        for i, group in enumerate(self.shape_groups):
            if group.fill_color is not None:
                group.fill_color.requires_grad = True
                self.color_vars.append(group.fill_color)
            if group.stroke_color is not None:
                group.stroke_color.requires_grad = True
                self.color_vars.append(group.stroke_color)

    def get_color_parameters(self):
        return self.color_vars

    def set_width_parameters(self):
        # stroke`s width optimization
        self.width_vars = []
        for i, path in enumerate(self.shapes):
            path.stroke_width.requires_grad = True
            self.width_vars.append(path.stroke_width)

    def get_width_parameters(self):
        return self.width_vars

    def pretty_save_svg(self, filename, width=None, height=None, shapes=None, shape_groups=None):
        width = self.canvas_width if width is None else width
        height = self.canvas_height if height is None else height
        shapes = self.shapes if shapes is None else shapes
        shape_groups = self.shape_groups if shape_groups is None else shape_groups

        self.save_svg(filename, width, height, shapes, shape_groups, use_gamma=False, background=None)

    def load_svg(self, path_svg):
        canvas_width, canvas_height, shapes, shape_groups = pydiffvg.svg_to_scene(path_svg)
        return canvas_width, canvas_height, shapes, shape_groups


def get_sdf(phi, **kwargs):
    import skfmm  # local import

    phi = (phi - 0.5) * 2
    if (phi.max() <= 0) or (phi.min() >= 0):
        return np.zeros(phi.shape).astype(np.float32)
    sd = skfmm.distance(phi, dx=1)

    flip_negative = kwargs.get('flip_negative', True)
    if flip_negative:
        sd = np.abs(sd)

    truncate = kwargs.get('truncate', 10)
    sd = np.clip(sd, -truncate, truncate)
    # print(f"max sd value is: {sd.max()}")

    zero2max = kwargs.get('zero2max', True)
    if zero2max and flip_negative:
        sd = sd.max() - sd
    elif zero2max:
        raise ValueError

    normalize = kwargs.get('normalize', 'sum')
    if normalize == 'sum':
        sd /= sd.sum()
    elif normalize == 'to1':
        sd /= sd.max()
    return sd


class SparseCoordInit:

    def __init__(self, pred, gt, format='[bs x c x 2D]', quantile_interval=200, nodiff_thres=0.1):
        if torch.is_tensor(pred):
            pred = pred.detach().cpu().numpy()
        if torch.is_tensor(gt):
            gt = gt.detach().cpu().numpy()

        if format == '[bs x c x 2D]':
            self.map = ((pred[0] - gt[0]) ** 2).sum(0)
            self.reference_gt = copy.deepcopy(np.transpose(gt[0], (1, 2, 0)))
        elif format == ['[2D x c]']:
            self.map = (np.abs(pred - gt)).sum(-1)
            self.reference_gt = copy.deepcopy(gt[0])
        else:
            raise ValueError

        # OptionA: Zero too small errors to avoid the error too small deadloop
        self.map[self.map < nodiff_thres] = 0
        quantile_interval = np.linspace(0., 1., quantile_interval)
        quantized_interval = np.quantile(self.map, quantile_interval)
        # remove redundant
        quantized_interval = np.unique(quantized_interval)
        quantized_interval = sorted(quantized_interval[1:-1])
        self.map = np.digitize(self.map, quantized_interval, right=False)
        self.map = np.clip(self.map, 0, 255).astype(np.uint8)
        self.idcnt = {}
        for idi in sorted(np.unique(self.map)):
            self.idcnt[idi] = (self.map == idi).sum()
        # remove smallest one to remove the correct region
        self.idcnt.pop(min(self.idcnt.keys()))

    def __call__(self):
        if len(self.idcnt) == 0:
            h, w = self.map.shape
            return [np.random.uniform(0, 1) * w, np.random.uniform(0, 1) * h]

        target_id = max(self.idcnt, key=self.idcnt.get)
        _, component, cstats, ccenter = cv2.connectedComponentsWithStats(
            (self.map == target_id).astype(np.uint8),
            connectivity=4
        )
        # remove cid = 0, it is the invalid area
        csize = [ci[-1] for ci in cstats[1:]]
        target_cid = csize.index(max(csize)) + 1
        center = ccenter[target_cid][::-1]
        coord = np.stack(np.where(component == target_cid)).T
        dist = np.linalg.norm(coord - center, axis=1)
        target_coord_id = np.argmin(dist)
        coord_h, coord_w = coord[target_coord_id]

        # replace_sampling
        self.idcnt[target_id] -= max(csize)
        if self.idcnt[target_id] == 0:
            self.idcnt.pop(target_id)
        self.map[component == target_cid] = 0
        return [coord_w, coord_h]


class RandomCoordInit:
    def __init__(self, canvas_width, canvas_height):
        self.canvas_width, self.canvas_height = canvas_width, canvas_height

    def __call__(self):
        w, h = self.canvas_width, self.canvas_height
        return [np.random.uniform(0, 1) * w, np.random.uniform(0, 1) * h]


class NaiveCoordInit:
    def __init__(self, pred, gt, format='[bs x c x 2D]', replace_sampling=True):
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(gt, torch.Tensor):
            gt = gt.detach().cpu().numpy()

        if format == '[bs x c x 2D]':
            self.map = ((pred[0] - gt[0]) ** 2).sum(0)
        elif format == ['[2D x c]']:
            self.map = ((pred - gt) ** 2).sum(-1)
        else:
            raise ValueError
        self.replace_sampling = replace_sampling

    def __call__(self):
        coord = np.where(self.map == self.map.max())
        coord_h, coord_w = coord[0][0], coord[1][0]
        if self.replace_sampling:
            self.map[coord_h, coord_w] = -1
        return [coord_w, coord_h]


class MaskCoordInit:
    """
    基于掩码的坐标初始化器。
    所有控制点只会在掩码内部采样，使得生成的SVG整体呈现掩码形状。
    
    示例用法:
        mask_path = "path/to/letter_A.png"  # 黑色区域为形状
        init_method = MaskCoordInit(mask_path, canvas_width=600, canvas_height=600)
        coord = init_method()  # 返回掩码内部的坐标
    """
    
    def __init__(self, mask_path, canvas_width, canvas_height, 
                 invert=False, sample_method='uniform', edge_weight=0.0):
        """
        Args:
            mask_path: 掩码图像路径（支持png/jpg，黑色区域为形状区域）
            canvas_width: 画布宽度
            canvas_height: 画布高度
            invert: 是否反转掩码（如果形状是白色而非黑色）
            sample_method: 采样方法
                - 'uniform': 均匀随机采样
                - 'edge': 优先边缘采样
                - 'center': 优先中心采样
                - 'grid': 网格均匀分布
            edge_weight: 边缘采样权重 (0-1)，越高越倾向于边缘
        """
        from PIL import Image
        
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.sample_method = sample_method
        self.edge_weight = edge_weight
        
        # 加载并处理掩码图像
        mask_img = Image.open(mask_path).convert('L')  # 转灰度
        mask_img = mask_img.resize((canvas_width, canvas_height), Image.LANCZOS)
        mask_array = np.array(mask_img)
        
        # 二值化：小于128为形状区域（黑色）
        if invert:
            self.mask = (mask_array >= 128).astype(np.uint8)
        else:
            self.mask = (mask_array < 128).astype(np.uint8)
        
        # 获取所有有效坐标
        self.valid_coords = np.argwhere(self.mask > 0)  # [N, 2] -> (y, x)
        
        if len(self.valid_coords) == 0:
            raise ValueError(f"掩码图像 {mask_path} 中没有有效区域！请检查图像。")
        
        # 计算边缘权重
        if sample_method == 'edge' or edge_weight > 0:
            self._compute_edge_weights()
        
        # 计算中心权重
        if sample_method == 'center':
            self._compute_center_weights()
        
        # 网格采样预处理
        if sample_method == 'grid':
            self._prepare_grid_sampling()
        
        self.sample_idx = 0
        print(f"[MaskCoordInit] 加载掩码: {mask_path}")
        print(f"[MaskCoordInit] 有效采样点数量: {len(self.valid_coords)}")
        print(f"[MaskCoordInit] 采样方法: {sample_method}")
    
    def _compute_edge_weights(self):
        """计算边缘距离权重"""
        from scipy import ndimage
        
        # 计算到边缘的距离
        dist_to_edge = ndimage.distance_transform_edt(self.mask)
        max_dist = dist_to_edge.max()
        
        if max_dist > 0:
            # 反转：边缘权重高
            self.edge_dist = 1 - (dist_to_edge / max_dist)
        else:
            self.edge_dist = np.ones_like(dist_to_edge)
        
        # 获取有效点的边缘权重
        self.edge_probs = self.edge_dist[self.valid_coords[:, 0], self.valid_coords[:, 1]]
        self.edge_probs = self.edge_probs / self.edge_probs.sum()
    
    def _compute_center_weights(self):
        """计算中心距离权重"""
        from scipy import ndimage
        
        # 计算到边缘的距离
        dist_to_edge = ndimage.distance_transform_edt(self.mask)
        max_dist = dist_to_edge.max()
        
        if max_dist > 0:
            # 中心权重高
            self.center_dist = dist_to_edge / max_dist
        else:
            self.center_dist = np.ones_like(dist_to_edge)
        
        # 获取有效点的中心权重
        self.center_probs = self.center_dist[self.valid_coords[:, 0], self.valid_coords[:, 1]]
        self.center_probs = self.center_probs / self.center_probs.sum()
    
    def _prepare_grid_sampling(self):
        """准备网格均匀采样"""
        # 将掩码区域划分为网格，每个网格取中心点
        self.grid_coords = []
        grid_size = max(10, int(np.sqrt(len(self.valid_coords) / 100)))  # 自适应网格大小
        
        for i in range(0, self.canvas_height, grid_size):
            for j in range(0, self.canvas_width, grid_size):
                # 检查网格区域内是否有有效点
                region = self.mask[i:min(i+grid_size, self.canvas_height), 
                                  j:min(j+grid_size, self.canvas_width)]
                if region.sum() > 0:
                    # 取该区域的中心或第一个有效点
                    local_coords = np.argwhere(region > 0)
                    center_idx = len(local_coords) // 2
                    local_y, local_x = local_coords[center_idx]
                    self.grid_coords.append([i + local_y, j + local_x])
        
        self.grid_coords = np.array(self.grid_coords)
        np.random.shuffle(self.grid_coords)
        print(f"[MaskCoordInit] 网格采样点数量: {len(self.grid_coords)}")
    
    def __call__(self):
        """返回掩码内部的一个坐标 [x, y]"""
        if self.sample_method == 'uniform':
            idx = np.random.randint(0, len(self.valid_coords))
            coord_y, coord_x = self.valid_coords[idx]
            
        elif self.sample_method == 'edge':
            idx = np.random.choice(len(self.valid_coords), p=self.edge_probs)
            coord_y, coord_x = self.valid_coords[idx]
            
        elif self.sample_method == 'center':
            idx = np.random.choice(len(self.valid_coords), p=self.center_probs)
            coord_y, coord_x = self.valid_coords[idx]
            
        elif self.sample_method == 'grid':
            if self.sample_idx >= len(self.grid_coords):
                self.sample_idx = 0
                np.random.shuffle(self.grid_coords)
            coord_y, coord_x = self.grid_coords[self.sample_idx]
            self.sample_idx += 1
            
        else:  # 默认uniform
            idx = np.random.randint(0, len(self.valid_coords))
            coord_y, coord_x = self.valid_coords[idx]
        
        # 混合边缘权重
        if self.edge_weight > 0 and self.sample_method == 'uniform':
            if np.random.random() < self.edge_weight:
                idx = np.random.choice(len(self.valid_coords), p=self.edge_probs)
                coord_y, coord_x = self.valid_coords[idx]
        
        return [float(coord_x), float(coord_y)]


class PainterOptimizer:

    def __init__(self,
                 renderer: Painter,
                 style: str,
                 num_iter: int,
                 lr_config: omegaconf.DictConfig,
                 trainable_bg: bool = False):
        self.renderer = renderer
        self.num_iter = num_iter
        self.trainable_bg = trainable_bg
        self.lr_config = lr_config

        # set optimized params via style
        self.optim_point, self.optim_color, self.optim_width = {
            "iconography": (True, True, False),
            "pixelart": (False, True, False),
            "low-poly": (True, True, False),
            "sketch": (True, False, False),
            "ink": (True, False, True),
            "painting": (True, True, True)
        }.get(style, (False, False, False))
        self.optim_bg = trainable_bg

        # set lr schedule
        schedule_cfg = lr_config.schedule
        if schedule_cfg.name == 'linear':
            self.lr_lambda = LinearDecayWithKeepLRLambda(init_lr=lr_config.point,
                                                         keep_ratio=schedule_cfg.keep_ratio,
                                                         decay_every=self.num_iter,
                                                         decay_ratio=schedule_cfg.decay_ratio)
        elif schedule_cfg.name == 'cosine':
            self.lr_lambda = CosineWithWarmupLRLambda(num_steps=self.num_iter,
                                                      warmup_steps=schedule_cfg.warmup_steps,
                                                      warmup_start_lr=schedule_cfg.warmup_start_lr,
                                                      warmup_end_lr=schedule_cfg.warmup_end_lr,
                                                      cosine_end_lr=schedule_cfg.cosine_end_lr)
        else:
            print(f"{schedule_cfg.name} is not support.")
            self.lr_lambda = None

        if style in ['pixelart']:
            self.lr_lambda = None

        self.point_optimizer = None
        self.color_optimizer = None
        self.width_optimizer = None
        self.bg_optimizer = None
        self.point_scheduler = None

    def init_optimizers(self, pid_delta: int = 0):
        # optimizer
        optim_cfg = self.lr_config.optim
        optim_name = optim_cfg.name

        params = {}
        if self.optim_point:
            self.renderer.set_point_parameters(pid_delta)
            params['point'] = self.renderer.get_point_parameters()
            self.point_optimizer = get_optimizer(optim_name, params['point'], self.lr_config.point, optim_cfg)

        if self.optim_color:
            self.renderer.set_color_parameters()
            params['color'] = self.renderer.get_color_parameters()
            self.color_optimizer = get_optimizer(optim_name, params['color'], self.lr_config.color, optim_cfg)

        if self.optim_width:
            self.renderer.set_width_parameters()
            params['width'] = self.renderer.get_width_parameters()
            if len(params['width']) > 0:
                self.width_optimizer = get_optimizer(optim_name, params['width'], self.lr_config.width, optim_cfg)

        if self.optim_bg:
            self.renderer.para_bg.requires_grad = True
            self.bg_optimizer = get_optimizer(optim_name, self.renderer.para_bg, self.lr_config.bg, optim_cfg)

        # lr schedule
        if self.lr_lambda is not None and self.optim_point:
            self.point_scheduler = LambdaLR(self.point_optimizer, lr_lambda=self.lr_lambda, last_epoch=-1)

    def add_params(self, point_params, color_params, width_params):
        if point_params is not None and len(point_params) > 0:
            self.point_optimizer.add_param_group({f'params': point_params})
        if color_params is not None and len(color_params) > 0:
            self.color_optimizer.add_param_group({f'params': color_params})
        if width_params is not None and len(width_params) > 0:
            self.width_optimizer.add_param_group({f'params': width_params})

    def update_lr(self):
        if self.point_scheduler is not None:
            self.point_scheduler.step()

    def zero_grad_(self):
        if self.point_optimizer is not None:
            self.point_optimizer.zero_grad()
        if self.color_optimizer is not None:
            self.color_optimizer.zero_grad()
        if self.width_optimizer is not None:
            self.width_optimizer.zero_grad()
        if self.bg_optimizer is not None:
            self.bg_optimizer.zero_grad()

    def step_(self):
        if self.point_optimizer is not None:
            self.point_optimizer.step()
        if self.color_optimizer is not None:
            self.color_optimizer.step()
        if self.width_optimizer is not None:
            self.width_optimizer.step()
        if self.bg_optimizer is not None:
            self.bg_optimizer.step()

    def get_lr(self) -> Dict:
        lr = {}
        if self.point_optimizer is not None:
            lr['pnt'] = self.point_optimizer.param_groups[0]['lr']
        if self.color_optimizer is not None:
            lr['clr'] = self.color_optimizer.param_groups[0]['lr']
        if self.width_optimizer is not None:
            lr['wd'] = self.width_optimizer.param_groups[0]['lr']
        if self.bg_optimizer is not None:
            lr['bg'] = self.bg_optimizer.param_groups[0]['lr']
        return lr


class LinearDecayWithKeepLRLambda:
    """apply in SIVE stage"""

    def __init__(self, init_lr, keep_ratio, decay_every, decay_ratio):
        self.init_lr = init_lr
        self.keep_ratio = keep_ratio
        self.decay_every = decay_every
        self.decay_ratio = decay_ratio

    def __call__(self, n):
        if n < self.keep_ratio * self.decay_every:
            return self.init_lr

        decay_time = n // self.decay_every
        decay_step = n % self.decay_every
        lr_s = self.decay_ratio ** decay_time
        lr_e = self.decay_ratio ** (decay_time + 1)
        r = decay_step / self.decay_every
        lr = lr_s * (1 - r) + lr_e * r
        return lr


class CosineWithWarmupLRLambda:
    """apply in VPSD stage"""

    def __init__(self, num_steps, warmup_steps, warmup_start_lr, warmup_end_lr, cosine_end_lr):
        self.n_steps = num_steps
        self.n_warmup = warmup_steps
        self.warmup_start_lr = warmup_start_lr
        self.warmup_end_lr = warmup_end_lr
        self.cosine_end_lr = cosine_end_lr

    def __call__(self, n):
        if n < self.n_warmup:
            # linearly warmup
            return self.warmup_start_lr + (n / self.n_warmup) * (self.warmup_end_lr - self.warmup_start_lr)
        else:
            # cosine decayed schedule
            return self.cosine_end_lr + 0.5 * (self.warmup_end_lr - self.cosine_end_lr) * (
                    1 + math.cos(math.pi * (n - self.n_warmup) / (self.n_steps - self.n_warmup)))
