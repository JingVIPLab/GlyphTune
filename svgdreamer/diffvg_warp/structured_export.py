# -*- coding: utf-8 -*-
"""
Structured SVG export — extends DiffVGState with `save_structured_svg`.

Groups SVG paths by stroke origin via centroid-based assignment, producing
output where each Chinese stroke becomes an independently editable <g> in
the final SVG (so designers can select per-stroke artistic elements in
Illustrator/Inkscape/Figma).
"""
import xml.etree.ElementTree as etree
from collections import defaultdict
from typing import Dict, Optional

import numpy as np
import pydiffvg

from .diffvg_state import DiffVGState


# ──────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────

def _shape_centroid_points(shape):
    """Return all sample points (N, 2) for a pydiffvg shape; None if unknown."""
    if isinstance(shape, pydiffvg.Path):
        return shape.points.data.cpu().numpy()
    if isinstance(shape, pydiffvg.Polygon):
        return shape.points.data.cpu().numpy()
    if isinstance(shape, pydiffvg.Circle):
        cx, cy = shape.center[0].item(), shape.center[1].item()
        return np.array([[cx, cy]], dtype=np.float32)
    if isinstance(shape, pydiffvg.Rect):
        cx = (shape.p_min[0].item() + shape.p_max[0].item()) / 2
        cy = (shape.p_min[1].item() + shape.p_max[1].item()) / 2
        return np.array([[cx, cy]], dtype=np.float32)
    if isinstance(shape, pydiffvg.Ellipse):
        cx, cy = shape.center[0].item(), shape.center[1].item()
        return np.array([[cx, cy]], dtype=np.float32)
    return None


def _assign_stroke(pts, stroke_masks, canvas_w, canvas_h):
    """Pick stroke_idx with max control-point coverage; -1 if none."""
    if pts is None or len(pts) == 0:
        return -1
    best_sid, best_cov = -1, 0
    for sid, mask in stroke_masks.items():
        H_m, W_m = mask.shape
        sx = (pts[:, 0] * W_m / canvas_w).round().astype(int).clip(0, W_m - 1)
        sy = (pts[:, 1] * H_m / canvas_h).round().astype(int).clip(0, H_m - 1)
        cov = int(mask[sy, sx].sum())
        if cov > best_cov:
            best_cov = cov
            best_sid = sid
    return best_sid


def _add_gradient_defs(defs, shape_groups):
    for i, sg in enumerate(shape_groups):
        for color_attr, suffix in [(sg.fill_color, 'fill'),
                                    (sg.stroke_color, 'stroke')]:
            if color_attr is None:
                continue
            if isinstance(color_attr, pydiffvg.LinearGradient):
                lg = color_attr
                grad = etree.SubElement(defs, 'linearGradient')
                grad.set('id', 'shape_{}_{}'.format(i, suffix))
                grad.set('x1', str(lg.begin[0].item()))
                grad.set('y1', str(lg.begin[1].item()))
                grad.set('x2', str(lg.end[0].item()))
                grad.set('y2', str(lg.end[1].item()))
                offsets = lg.offsets.data.cpu().numpy()
                for j in range(offsets.shape[0]):
                    stop = etree.SubElement(grad, 'stop')
                    stop.set('offset', str(offsets[j]))
                    c = lg.stop_colors[j, :]
                    stop.set('stop-color', 'rgb({}, {}, {})'.format(
                        int(255 * c[0]), int(255 * c[1]), int(255 * c[2])))
                    stop.set('stop-opacity', '{}'.format(c[3]))
            elif isinstance(color_attr, pydiffvg.RadialGradient):
                lg = color_attr
                grad = etree.SubElement(defs, 'radialGradient')
                grad.set('id', 'shape_{}_{}'.format(i, suffix))
                grad.set('cx', str(lg.center[0].item()))
                grad.set('cy', str(lg.center[1].item()))
                grad.set('r', str(lg.radius[0].item()))
                offsets = lg.offsets.data.cpu().numpy()
                for j in range(offsets.shape[0]):
                    stop = etree.SubElement(grad, 'stop')
                    stop.set('offset', str(offsets[j]))
                    c = lg.stop_colors[j, :]
                    stop.set('stop-color', 'rgb({}, {}, {})'.format(
                        int(255 * c[0]), int(255 * c[1]), int(255 * c[2])))
                    stop.set('stop-opacity', '{}'.format(c[3]))


def _write_shape_xml(g, shapes, shape_group, i):
    """Adapted from DiffVGState.save_svg — write one shape_group into parent g."""
    shape = shapes[shape_group.shape_ids[0]]
    shape_node = None

    if isinstance(shape, pydiffvg.Circle):
        shape_node = etree.SubElement(g, 'circle')
        shape_node.set('r', str(shape.radius.item()))
        shape_node.set('cx', str(shape.center[0].item()))
        shape_node.set('cy', str(shape.center[1].item()))
    elif isinstance(shape, pydiffvg.Polygon):
        shape_node = etree.SubElement(g, 'polygon')
        points = shape.points.data.cpu().numpy()
        pts_str = ''
        for j in range(shape.points.shape[0]):
            pts_str += '{} {}'.format(points[j, 0], points[j, 1])
            if j != shape.points.shape[0] - 1:
                pts_str += ' '
        shape_node.set('points', pts_str)
    elif isinstance(shape, pydiffvg.Path):
        path_str = ''
        for j_idx, shape_id in enumerate(shape_group.shape_ids):
            sub = shapes[shape_id]
            if not isinstance(sub, pydiffvg.Path):
                continue
            if j_idx == 0:
                shape_node = etree.SubElement(g, 'path')
            num_segments = sub.num_control_points.shape[0]
            ncp = sub.num_control_points.data.cpu().numpy()
            points = sub.points.data.cpu().numpy()
            num_points = sub.points.shape[0]
            path_str += 'M {} {}'.format(points[0, 0], points[0, 1])
            point_id = 1
            for jj in range(num_segments):
                if ncp[jj] == 0:
                    p = point_id % num_points
                    path_str += ' L {} {}'.format(points[p, 0], points[p, 1])
                    point_id += 1
                elif ncp[jj] == 1:
                    p1 = (point_id + 1) % num_points
                    path_str += ' Q {} {} {} {}'.format(
                        points[point_id, 0], points[point_id, 1],
                        points[p1, 0], points[p1, 1])
                    point_id += 2
                elif ncp[jj] == 2:
                    p2 = (point_id + 2) % num_points
                    path_str += ' C {} {} {} {} {} {}'.format(
                        points[point_id, 0], points[point_id, 1],
                        points[point_id + 1, 0], points[point_id + 1, 1],
                        points[p2, 0], points[p2, 1])
                    point_id += 3
        if shape_node is not None:
            shape_node.set('d', path_str)
    elif isinstance(shape, pydiffvg.Rect):
        shape_node = etree.SubElement(g, 'rect')
        shape_node.set('x', str(shape.p_min[0].item()))
        shape_node.set('y', str(shape.p_min[1].item()))
        shape_node.set('width', str(shape.p_max[0].item() - shape.p_min[0].item()))
        shape_node.set('height', str(shape.p_max[1].item() - shape.p_min[1].item()))
    elif isinstance(shape, pydiffvg.Ellipse):
        shape_node = etree.SubElement(g, 'ellipse')
        shape_node.set('cx', str(shape.center[0].item()))
        shape_node.set('cy', str(shape.center[1].item()))
        shape_node.set('rx', str(shape.radius[0].item()))
        shape_node.set('ry', str(shape.radius[1].item()))

    if shape_node is None:
        return

    shape_node.set('stroke-width', str(2 * shape.stroke_width.data.cpu().item()))
    if shape_group.fill_color is not None:
        if isinstance(shape_group.fill_color, pydiffvg.LinearGradient):
            shape_node.set('fill', 'url(#shape_{}_fill)'.format(i))
        else:
            c = shape_group.fill_color.data.cpu().numpy()
            shape_node.set('fill', 'rgb({}, {}, {})'.format(
                int(255 * c[0]), int(255 * c[1]), int(255 * c[2])))
            shape_node.set('opacity', str(c[3]))
    else:
        shape_node.set('fill', 'none')
    if shape_group.stroke_color is not None:
        if isinstance(shape_group.stroke_color, pydiffvg.LinearGradient):
            shape_node.set('stroke', 'url(#shape_{}_stroke)'.format(i))
        else:
            c = shape_group.stroke_color.data.cpu().numpy()
            shape_node.set('stroke', 'rgb({}, {}, {})'.format(
                int(255 * c[0]), int(255 * c[1]), int(255 * c[2])))
            shape_node.set('stroke-opacity', str(c[3]))
        shape_node.set('stroke-linecap', 'round')
        shape_node.set('stroke-linejoin', 'round')


# ──────────────────────────────────────────────────────────────────────────
# main public method (monkey-patched onto DiffVGState)
# ──────────────────────────────────────────────────────────────────────────

def save_structured_svg(self,
                         filename,
                         stroke_masks: Dict[int, np.ndarray],
                         width: Optional[int] = None,
                         height: Optional[int] = None,
                         shapes=None,
                         shape_groups=None) -> Dict[int, int]:
    """
    Save SVG with paths grouped into <g id="stroke_N"> by stroke origin.

    Args:
        filename: output SVG path (str or pathlib.Path).
        stroke_masks: dict mapping stroke_idx (int) to a binary mask
            np.ndarray of shape (H, W) with True (or 1) inside the stroke.
            Resolution can differ from canvas — internally rescaled.
        width, height: canvas dims (default: self.canvas_*).
        shapes, shape_groups: pydiffvg lists (default: self.*).

    Returns:
        dict {stroke_idx: number_of_paths_assigned}. Key -1 means "unassigned"
        (centroid outside all selected stroke masks).
    """
    width = self.canvas_width if width is None else width
    height = self.canvas_height if height is None else height
    shapes = self.shapes if shapes is None else shapes
    shape_groups = self.shape_groups if shape_groups is None else shape_groups

    # 1. Per shape_group: control-point coverage → assigned stroke_idx
    assignments = []
    for sg in shape_groups:
        shape = shapes[sg.shape_ids[0]]
        pts = _shape_centroid_points(shape)
        sid = _assign_stroke(pts, stroke_masks, width, height)
        assignments.append(sid)

    # 2. SVG root + gradient defs
    root = etree.Element('svg')
    root.set('version', '1.1')
    root.set('xmlns', 'http://www.w3.org/2000/svg')
    root.set('width', str(width))
    root.set('height', str(height))
    defs = etree.SubElement(root, 'defs')
    _add_gradient_defs(defs, shape_groups)

    # 3. Group shape_group indices by stroke_idx
    by_stroke = defaultdict(list)
    for idx, sid in enumerate(assignments):
        by_stroke[sid].append(idx)

    sorted_strokes = sorted([s for s in by_stroke.keys() if s >= 0])
    if -1 in by_stroke:
        sorted_strokes.append(-1)

    # 4. Emit one <g> per stroke
    counts = {}
    for sid in sorted_strokes:
        g = etree.SubElement(root, 'g')
        g.set('id', 'stroke_{}'.format(sid) if sid >= 0 else 'unassigned')
        for orig_idx in by_stroke[sid]:
            _write_shape_xml(g, shapes, shape_groups[orig_idx], orig_idx)
        counts[sid] = len(by_stroke[sid])

    with open(str(filename), 'w') as f:
        f.write(pydiffvg.prettify(root))

    return counts


def save_per_stroke_svgs(self,
                          filename_template,
                          stroke_masks: Dict[int, np.ndarray],
                          width: Optional[int] = None,
                          height: Optional[int] = None,
                          shapes=None,
                          shape_groups=None,
                          include_unassigned: bool = False) -> Dict[int, int]:
    """
    Save one SVG file per stroke. Each file contains only the paths assigned
    to that stroke (same canvas size as the full SVG, so files can be
    overlaid/composed externally).

    Args:
        filename_template: Path template with one ``{}`` placeholder for the
            stroke index, e.g. ``"/path/finetune_final_p0_s{}.svg"``.
        stroke_masks: dict {stroke_idx: np.ndarray (H, W) bool}.
        include_unassigned: if True, also emit a "_sNA.svg" file for paths
            whose centroid fell outside all stroke masks.

    Returns:
        dict {stroke_idx: number_of_paths_written}.  -1 means unassigned.
    """
    if '{}' not in str(filename_template):
        raise ValueError("filename_template must contain a single '{}' placeholder")

    width = self.canvas_width if width is None else width
    height = self.canvas_height if height is None else height
    shapes = self.shapes if shapes is None else shapes
    shape_groups = self.shape_groups if shape_groups is None else shape_groups

    # Same assignment logic as save_structured_svg
    assignments = []
    for sg in shape_groups:
        shape = shapes[sg.shape_ids[0]]
        pts = _shape_centroid_points(shape)
        sid = _assign_stroke(pts, stroke_masks, width, height)
        assignments.append(sid)

    by_stroke = defaultdict(list)
    for idx, sid in enumerate(assignments):
        by_stroke[sid].append(idx)

    counts = {}
    for sid, idxs in by_stroke.items():
        if sid < 0 and not include_unassigned:
            continue
        if not idxs:
            continue

        # One SVG per stroke
        root = etree.Element('svg')
        root.set('version', '1.1')
        root.set('xmlns', 'http://www.w3.org/2000/svg')
        root.set('width', str(width))
        root.set('height', str(height))
        defs = etree.SubElement(root, 'defs')

        # Only register gradient defs for paths actually in this file
        sub_groups = [shape_groups[i] for i in idxs]
        _add_gradient_defs(defs, sub_groups)

        g = etree.SubElement(root, 'g')
        g.set('id', 'stroke_{}'.format(sid) if sid >= 0 else 'unassigned')
        # Note: rewrite shape indices so gradient url(#shape_K_*) refs stay consistent
        # with the subset's local enumeration
        for local_i, orig_idx in enumerate(idxs):
            _write_shape_xml(g, shapes, shape_groups[orig_idx], local_i)

        fname_key = sid if sid >= 0 else 'NA'
        fname = str(filename_template).format(fname_key)
        with open(fname, 'w') as f:
            f.write(pydiffvg.prettify(root))

        counts[sid] = len(idxs)

    return counts


# Monkey-patch onto DiffVGState so any Painter subclass inherits both methods
DiffVGState.save_structured_svg = save_structured_svg
DiffVGState.save_per_stroke_svgs = save_per_stroke_svgs
