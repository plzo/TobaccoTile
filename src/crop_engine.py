#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
桌面工具的图像裁剪、杂质粘贴与标注引擎。
输出格式: .aqlabel + 从 1 开始递增的文件名
"""

import cv2
import numpy as np
import os
import random
from pathlib import Path
from math import isfinite
from numbers import Integral, Real
from threading import Event
from shapely.geometry import Polygon, box
import label_pb2
from google.protobuf.any_pb2 import Any
from google.protobuf.wrappers_pb2 import StringValue


class _ProcessingCancelled(Exception):
    """内部取消信号；已输出的文件保留，不作为完整任务报告成功。"""


def _check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise _ProcessingCancelled()


class CropEngine:
    def __init__(self, bg_path, obj_path, output_path, crop_height=60, overlap=30,
                 repeat_time=1, edge_rate=0.2, paste_density=1.0, callback=None,
                 output_mode="crop", label_format="segment", cancel_event: Event = None):
        """
        初始化裁剪引擎
        
        参数:
            bg_path: 背景图像文件夹
            obj_path: 目标物体文件夹
            output_path: 输出文件夹
            crop_height: 裁剪高度
            overlap: 重叠距离
            repeat_time: 重复次数
            edge_rate: 边界率
            callback: 进度回调函数
            label_format: 标签格式 "segment" 或 "detection"
            cancel_event: 可选 threading.Event，设置后停止后续输出
        """
        if not bg_path or not str(bg_path).strip():
            raise ValueError("背景图像路径不能为空")
        if not output_path or not str(output_path).strip():
            raise ValueError("输出路径不能为空")
        self.bg_path = Path(bg_path)
        self.obj_path = Path(obj_path) if obj_path and str(obj_path).strip() else None
        self.output_path = Path(output_path)
        self.crop_height = crop_height
        self.overlap = overlap
        self.repeat_time = repeat_time
        self.edge_rate = edge_rate
        self.paste_density = paste_density
        self.callback = callback
        self.output_mode = output_mode
        self.label_format = label_format
        self.cancel_event = cancel_event
        self.validate_parameters()

        self.bg_images = []
        self.obj_images = []

    def validate_parameters(self):
        """在创建输出前校验参数，避免无效步长和无效处理次数。"""
        for name, value in (("裁剪高度", self.crop_height), ("重复次数", self.repeat_time)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name}必须是正整数")
        if (isinstance(self.overlap, bool) or not isinstance(self.overlap, Integral)
                or not 0 <= self.overlap < self.crop_height):
            raise ValueError("重叠距离必须是整数，且满足 0 <= overlap < crop_height")
        for name, value, upper in (("边缘率", self.edge_rate, 1),
                                   ("杂质密度", self.paste_density, 10)):
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not isfinite(value) or not 0 <= value <= upper):
                raise ValueError(f"{name}必须在 0 到 {upper} 之间")
        if self.output_mode not in {"crop", "full"}:
            raise ValueError("输出模式必须是 crop 或 full")
        if self.label_format not in {"segment", "detection"}:
            raise ValueError("标签格式必须是 segment 或 detection")

    def log(self, message):
        """日志输出"""
        try:
            if self.callback:
                self.callback(message)
            else:
                print(message)
        except UnicodeEncodeError:
            # 如果 callback 无法处理 Unicode，尝试 ascii 替代
            safe_msg = message.replace("✓", "[OK]").replace("✗", "[ERROR]")
            if self.callback:
                self.callback(safe_msg)
            else:
                print(safe_msg)
    
    def crop(self):
        """主裁剪流程；正常完成返回 True，取消返回 False，失败抛出异常。"""
        try:
            _check_cancelled(self.cancel_event)
            self.validate_parameters()
            self.log("1. 准备输出目录...")
            self.prepare_directories()
            
            self.log("2. 加载背景图像...")
            self.load_bg_images()
            
            self.log(f"   找到 {len(self.bg_images)} 个背景图像")
            
            self.log("3. 加载杂质库...")
            self.load_obj_images()
            
            self.log(f"   找到 {len(self.obj_images)} 个杂质图像")
            self.log(f"   杂质密度: {self.paste_density} (每100px高度粘贴数)")
            self.log(f"   标签格式: {self.label_format} (segment/detection)")
            
            if not self.bg_images:
                raise ValueError("未找到背景图像")
            # 杂质库可以为空，允许只裁剪背景

            if self.output_mode == "full":
                return self.output_full_images()
            
            self.log("4. 开始处理图像...")
            
            # 计算总的处理项数
            total_items = len(self.bg_images) * self.repeat_time
            processed_items = 0
            
            # 使用单进程保证文件名从 1 开始递增
            counter = 1
            for bg_idx, bg_image_path in enumerate(self.bg_images, 1):
                _check_cancelled(self.cancel_event)
                for repeat_idx in range(self.repeat_time):
                    _check_cancelled(self.cancel_event)
                    counter = process_background_with_counter(
                        (bg_idx, bg_image_path, repeat_idx, self.obj_images, 
                         self.crop_height, self.overlap, self.edge_rate, self.paste_density,
                         self.output_path, counter, self.label_format),
                        self.log, self.cancel_event
                    )
                    processed_items += 1
                    progress_pct = int((processed_items / total_items) * 100)
                    self.log(f"   进度: {progress_pct}% ({processed_items}/{total_items})")
            
            _check_cancelled(self.cancel_event)
            self.log("[OK] 所有处理完成!")
            return True

        except _ProcessingCancelled:
            self.log("[CANCELLED] 任务已取消，已生成文件予以保留；再次运行请选择空输出目录。")
            return False
        except Exception as e:
            self.log(f"[ERROR] {str(e)}")
            raise

    def output_full_images(self):
        """输出粘贴杂质后的整图，并保留/追加 Segment 标签"""
        self.log("4. 开始处理图像（整图输出）...")

        total_items = len(self.bg_images) * self.repeat_time
        processed_items = 0
        counter = 1

        for bg_idx, bg_image_path in enumerate(self.bg_images, 1):
            _check_cancelled(self.cancel_event)
            for repeat_idx in range(self.repeat_time):
                _check_cancelled(self.cancel_event)
                counter = process_background_full_image(
                    (bg_idx, bg_image_path, repeat_idx, self.obj_images,
                     self.edge_rate, self.paste_density, self.output_path, counter, self.label_format),
                    self.log, self.cancel_event
                )
                processed_items += 1
                progress_pct = int((processed_items / total_items) * 100)
                self.log(f"   进度: {progress_pct}% ({processed_items}/{total_items})")

        _check_cancelled(self.cancel_event)
        self.log("[OK] 所有处理完成!")
        return True

    def prepare_directories(self):
        """仅允许 source/label 不存在或为空；不删除、覆盖已有数据。"""
        source_dir = self.output_path / "source"
        label_dir = self.output_path / "label"
        for directory in (source_dir, label_dir):
            if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
                raise FileExistsError(
                    f"输出目录必须为空：{directory}。请另选输出目录；已有数据不会删除或覆盖。"
                )

        source_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        
        self.log(f"   输出目录: {self.output_path}")
    
    def load_bg_images(self):
        """加载背景图像 - 支持中文路径和递归搜索"""
        img_extensions = {".png", ".jpg", ".jpeg", ".bmp"}
        images = []
        try:
            # 使用 os.walk 遍历所有子目录（支持中文路径）
            for root, dirs, files in os.walk(str(self.bg_path)):
                for file in files:
                    if Path(file).suffix.lower() in img_extensions:
                        images.append(Path(root) / file)
            self.bg_images = sorted(images)
        except Exception as e:
            self.log(f"加载背景图像失败: {e}")
            raise
    
    def load_obj_images(self):
        """加载杂质库图像 - 支持中文路径和递归搜索，路径为空时允许只裁剪背景"""
        img_extensions = {".png", ".jpg", ".jpeg", ".bmp"}
        images = []
        try:
            if not self.obj_path or str(self.obj_path).strip() == '' or not os.path.isdir(self.obj_path):
                self.obj_images = []
                self.log("提示：杂质库路径为空，将只裁剪背景图，不粘贴杂质。")
                return
            # 使用 os.walk 遍历所有子目录（支持中文路径）
            for root, dirs, files in os.walk(str(self.obj_path)):
                for file in files:
                    if Path(file).suffix.lower() in img_extensions:
                        images.append(Path(root) / file)
            self.obj_images = sorted(images)
            if not self.obj_images:
                self.log("提示：杂质库为空，将只裁剪背景图，不粘贴杂质。")
        except Exception as e:
            self.log(f"加载杂质库图像失败: {e}")
            raise


def cv_imread(path):
    """支持中文路径的 cv2.imread"""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), -1)


def cv_imwrite(path, img):
    """支持中文路径，独占创建 PNG 文件，禁止覆盖。"""
    success, encoded = cv2.imencode(".png", img)
    if not success:
        raise OSError(f"无法编码图像：{path}")
    with open(path, "xb") as f:
        f.write(encoded.tobytes())


def save_label(dst_file, label):
    """保存 protobuf label 到 .aqlabel 文件"""
    with open(dst_file, "xb") as f:
        f.write(label.SerializeToString())


def merge_polygons(polygons, distance=3):
    """
    合并相交或距离小于distance的矩形框。
    
    参数:
        polygons: 列表，每个元素是一个矩形框，格式为[x, y, w, h]，x,y是左上点坐标，w是宽度，h是高度。
        distance: 两个矩形框的最小合并距离，默认值为3。
    
    返回:
        合并后的矩形框列表。
    """
    if not polygons:
        return []
    
    # 将输入转换为更易处理的格式：每个矩形表示为 (x1, y1, x2, y2)
    rects = []
    for poly in polygons:
        x, y, w, h = poly
        x1 = x
        y1 = y
        x2 = x + w
        y2 = y + h
        rects.append((x1, y1, x2, y2))
    
    changed = True
    while changed:
        changed = False
        new_rects = []
        merged_flags = [False] * len(rects)

        for i in range(len(rects)):
            if merged_flags[i]:
                continue
            # 当前正在合并的矩形，随着合并实时更新
            current = list(rects[i])  # [x1, y1, x2, y2]

            for j in range(i + 1, len(rects)):
                if merged_flags[j]:
                    continue
                r2 = rects[j]

                # 基于当前合并后的矩形计算与 r2 的分离距离
                dx = max(current[0] - r2[2], r2[0] - current[2], 0)
                dy = max(current[1] - r2[3], r2[1] - current[3], 0)
                dist = max(dx, dy)

                # 相交或距离阈值内（包含等于）都合并
                if dist <= distance:
                    current[0] = min(current[0], r2[0])
                    current[1] = min(current[1], r2[1])
                    current[2] = max(current[2], r2[2])
                    current[3] = max(current[3], r2[3])
                    merged_flags[j] = True
                    changed = True

            new_rects.append(tuple(current))

        rects = new_rects
    
    # 转换回原始格式 [x, y, w, h]
    merged_polygons = []
    for rect in rects:
        x1, y1, x2, y2 = rect
        x = x1
        y = y1
        w = x2 - x1
        h = y2 - y1
        merged_polygons.append([x, y, w, h])
    
    return merged_polygons


def to_segment_label(save_path, contours_list, width, height, defect_name="NG"):
    """生成 Segment 格式的 label，使用真实多边形轮廓"""
    label = label_pb2.Label()
    label.dataset_type = label_pb2.Label.DataSetType.Segment
    label.img_size.width = width
    label.img_size.height = height

    for contours in contours_list:
        for contour in contours:
            pts = contour.reshape(-1, 2)
            if len(pts) < 3:
                continue
            region = label_pb2.Region()
            region.name = defect_name
            for x, y in pts:
                p = label_pb2.Point2f()
                p.x = float(x)
                p.y = float(y)
                region.polygon.outer.points.append(p)
            name_any = Any()
            name_any.Pack(StringValue(value=defect_name))
            region.ext_info["name"].CopyFrom(name_any)
            label.regions.append(region)

    save_label(save_path, label)


def contours_to_rects(contours_list):
    """Convert contours to bounding rectangles [x, y, w, h] format."""
    rects = []
    for contours in contours_list:
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            rects.append([x, y, w, h])
    return rects


def to_detection_label(save_path, contours_list, width, height, defect_name="NG"):
    """生成 Detection 格式的 label，使用轮廓外接矩形"""
    rects = contours_to_rects(contours_list)
    # 合并所有相交或相邻矩形，避免重叠框
    rects = merge_polygons(rects, distance=0)
    
    label = label_pb2.Label()
    label.dataset_type = label_pb2.Label.DataSetType.Detection
    label.img_size.width = width
    label.img_size.height = height
    
    for rect in rects:
        region = label_pb2.Region()
        region.name = defect_name
        
        # 创建四个点（左上、右上、右下、左下）
        pt1 = label_pb2.Point2f()
        pt1.x = rect[0]
        pt1.y = rect[1]
        
        pt2 = label_pb2.Point2f()
        pt2.x = rect[0] + rect[2]
        pt2.y = rect[1]
        
        pt3 = label_pb2.Point2f()
        pt3.x = rect[0] + rect[2]
        pt3.y = rect[1] + rect[3]
        
        pt4 = label_pb2.Point2f()
        pt4.x = rect[0]
        pt4.y = rect[1] + rect[3]
        
        region.polygon.outer.points.append(pt1)
        region.polygon.outer.points.append(pt2)
        region.polygon.outer.points.append(pt3)
        region.polygon.outer.points.append(pt4)
        
        name_any = Any()
        name_any.Pack(StringValue(value=defect_name))
        region.ext_info["name"].CopyFrom(name_any)
        
        label.regions.append(region)
    
    save_label(save_path, label)


def from_label_points(label_file):
    """从 .aqlabel 读取 polygon 点集合（背景原始缺陷）"""
    points_list = []
    lbl = label_pb2.Label()
    with open(label_file, "rb") as f:
        lbl.ParseFromString(f.read())
    for region in lbl.regions:
        pts = np.array([[p.x, p.y] for p in region.polygon.outer.points], dtype=np.float32)
        points_list.append(pts)
    return points_list


def find_label_file_for_image(img_path: Path):
    """在 label 目录中找到与图片同名的 label 文件，兼容 bg_root/{source,label} 结构"""
    stem_lower = img_path.stem.lower()
    candidates = []

    search_dirs = []
    # 1) 图片所在目录的同级 label 目录
    search_dirs.append(img_path.parent / "label")
    # 2) 若图片在 source 目录下，再尝试上一级的 label 目录
    if img_path.parent.name.lower() == "source":
        search_dirs.append(img_path.parent.parent / "label")
    # 3) 同级目录兜底
    search_dirs.append(img_path.parent)
    # 4) 若在 source 目录下，再兜底到上一级
    if img_path.parent.name.lower() == "source":
        search_dirs.append(img_path.parent.parent)

    seen = set()
    for d in search_dirs:
        if d in seen or not d or not d.exists() or not d.is_dir():
            continue
        seen.add(d)
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() == ".aqlabel" and p.stem.lower() == stem_lower:
                candidates.append(p)

    candidates = sorted(candidates, key=lambda p: str(p).lower())
    return candidates[0] if candidates else None


def check_overlap_bboxes(contours1, contours2, min_distance=0):
    """使用外接矩形判断是否相交，或最近距离小于阈值(min_distance)。"""
    for c1 in contours1:
        pts1 = c1.reshape(-1, 2)
        if len(pts1) < 3:
            continue
        min_x1, min_y1, max_x1, max_y1 = Polygon(pts1).bounds
        b1 = box(min_x1, min_y1, max_x1, max_y1)
        for c2 in contours2:
            pts2 = c2.reshape(-1, 2)
            if len(pts2) < 3:
                continue
            min_x2, min_y2, max_x2, max_y2 = Polygon(pts2).bounds
            b2 = box(min_x2, min_y2, max_x2, max_y2)
            if b1.intersects(b2):
                return True
            if min_distance > 0 and b1.distance(b2) < min_distance:
                return True
    return False


def fill_contours(image, contours):
    """用周围像素值填充轮廓区域，消除边缘小缺陷"""
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, contours, -1, (255), thickness=cv2.FILLED)
    return cv2.inpaint(image, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


def build_pasted_background(bg_path, obj_images, edge_rate, paste_density, logger):
    """在整图上粘贴杂质，返回粘贴后的图像与原始/粘贴的掩膜和轮廓"""
    bg_path_obj = Path(bg_path)
    bg_img = cv_imread(str(bg_path))
    if bg_img is None:
        raise ValueError(f"无法读取背景图像: {bg_path_obj}")

    h, w = bg_img.shape[:2]
    if len(bg_img.shape) < 3:
        bg_img = cv2.cvtColor(bg_img, cv2.COLOR_GRAY2BGR)

    # 原始标签与粘贴杂质的掩膜和轮廓
    orig_mask_union = np.zeros((h, w), dtype=np.uint8)
    pasted_mask_union = np.zeros((h, w), dtype=np.uint8)
    orig_contours = []
    pasted_contours = []
    bg_label_file = find_label_file_for_image(bg_path_obj)
    if bg_label_file and bg_label_file.exists():
        points_list = from_label_points(str(bg_label_file))
        for pts in points_list:
            if len(pts) < 3:
                continue
            mask = np.zeros((h, w), dtype=np.uint8)
            pts_i32 = pts.astype(np.int32)
            contours = [pts_i32]
            cv2.fillPoly(mask, contours, color=255)
            orig_contours.extend(contours)
            orig_mask_union = cv2.bitwise_or(orig_mask_union, mask)
    else:
        logger(f"   提示：未找到原始label文件，与 {bg_path_obj.name} 同名")

    # 依据背景高度与密度计算新增杂质数，再扣除已有轮廓数。
    paste_num = int(h * paste_density / 100)
    paste_num = max(0, paste_num - len(orig_contours))

    # 粘贴杂质
    if obj_images:
        for _ in range(paste_num):
            obj_path = random.choice(obj_images)
            obj_img = cv_imread(str(obj_path))
            if obj_img is None:
                raise ValueError(f"无法读取杂质图像: {obj_path}")
            if len(obj_img.shape) < 3:
                obj_img = cv2.cvtColor(obj_img, cv2.COLOR_GRAY2BGR)

            obj_h, obj_w = obj_img.shape[:2]
            max_x = max(0, w - obj_w)
            max_y = max(0, h - obj_h)
            if max_x <= 0 or max_y <= 0:
                continue

            # 尝试多次，选不相交位置
            for _try in range(10):
                rx = random.random()
                if rx < edge_rate / 2:
                    px = 0
                elif rx > 1.0 - edge_rate / 2:
                    px = max_x
                else:
                    px = random.randint(0, max_x)
                py = random.randint(0, max_y)

                mask = np.zeros((h, w), dtype=np.uint8)
                if obj_img.shape[2] >= 4:
                    alpha = obj_img[:, :, 3]
                    mask[py:py+obj_h, px:px+obj_w] = (alpha > 0).astype(np.uint8) * 255
                else:
                    mask[py:py+obj_h, px:px+obj_w] = 255

                new_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not new_contours:
                    rect = np.array([
                        [[px, py]],
                        [[px + obj_w, py]],
                        [[px + obj_w, py + obj_h]],
                        [[px, py + obj_h]]
                    ], dtype=np.int32)
                    new_contours = [rect]
                    mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(mask, new_contours, color=255)

                existing_contours = orig_contours + pasted_contours
                if not check_overlap_bboxes(existing_contours, new_contours, min_distance=100):
                    break
            else:
                continue

            # 粘贴图像（考虑 alpha）
            if obj_img.shape[2] >= 4:
                alpha = obj_img[:, :, 3:4] / 255.0
                obj_rgb = obj_img[:, :, :3]
                bg_img[py:py+obj_h, px:px+obj_w] = (
                    bg_img[py:py+obj_h, px:px+obj_w] * (1 - alpha) + obj_rgb * alpha
                ).astype(np.uint8)
            else:
                bg_img[py:py+obj_h, px:px+obj_w] = obj_img[:, :, :3]

            pasted_contours.extend(new_contours)
            pasted_mask_union = cv2.bitwise_or(pasted_mask_union, mask)

    return bg_img, orig_mask_union, pasted_mask_union, orig_contours, pasted_contours


def process_background_with_counter(args, logger, cancel_event=None):
    """处理单个背景图像（带计数器用于顺序文件名），支持 Segment 多边形与边缘小缺陷过滤"""
    (bg_idx, bg_path, repeat_idx, obj_images, crop_height, overlap,
     edge_rate, paste_density, output_path, counter, label_format) = args

    def keep_contour(crop_h, contour):
        """过滤上下边缘缺陷：触顶/触底且高度<20抹除；任一边<10抹除；极小点抹除。"""
        x, y0, w0, h0 = cv2.boundingRect(contour)
        if ((y0 == 0 or y0 + h0 == crop_h) and h0 < 20):
            return False
        if (w0 < 10 or h0 < 10):
            return False
        if (w0 < 4 and h0 < 4):
            return False
        return True

    _check_cancelled(cancel_event)
    bg_path_obj = Path(bg_path)
    logger(f"   正在处理背景图像: {bg_path_obj.name} (第 {bg_idx} 个，重复 {repeat_idx + 1})")

    bg_img, orig_mask_union, pasted_mask_union, orig_contours, pasted_contours = build_pasted_background(bg_path, obj_images, edge_rate, paste_density, logger)

    h, w = bg_img.shape[:2]

    # 生成裁剪框（整幅宽度，按高度滑动）
    crop_boxes = []
    y = 0
    while y + crop_height <= h:
        crop_boxes.append((0, y, w, y + crop_height))
        y += crop_height - overlap

    # 遍历每个裁剪框，先加入原始缺陷，再尝试粘贴新杂质（避免重叠）
    for _, (x1, y1, x2, y2) in enumerate(crop_boxes):
        _check_cancelled(cancel_event)
        crop_box = bg_img[y1:y2, x1:x2].copy()

        sub_contours_all = []

        # 原始缺陷（需要小缺陷过滤）
        sub_orig_mask = orig_mask_union[y1:y2, x1:x2]
        if np.any(sub_orig_mask > 0):
            contours, _ = cv2.findContours(sub_orig_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                if not keep_contour(crop_box.shape[0], c):
                    crop_box = fill_contours(crop_box, [c])
                    continue
                sub_contours_all.append(c)

        # 粘贴缺陷（不做过滤）
        sub_pasted_mask = pasted_mask_union[y1:y2, x1:x2]
        if np.any(sub_pasted_mask > 0):
            contours, _ = cv2.findContours(sub_pasted_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                if not keep_contour(crop_box.shape[0], c):
                    crop_box = fill_contours(crop_box, [c])
                    continue
                sub_contours_all.append(c)

        contours_out = [sub_contours_all] if sub_contours_all else []

        # 输出图像和标签作为一组完成，下一组输出前再检查取消。
        _check_cancelled(cancel_event)
        image_filename = f"{counter}.png"
        image_path = output_path / "source" / image_filename
        cv_imwrite(str(image_path), crop_box)

        # 保存 Segment 标签
        label_filename = f"{counter}.aqlabel"
        label_path = output_path / "label" / label_filename
        if label_format == "detection":
            to_detection_label(str(label_path), contours_out, crop_box.shape[1], crop_box.shape[0])
        else:
            to_segment_label(str(label_path), contours_out, crop_box.shape[1], crop_box.shape[0])

        logger(f"      └─ 已生成: {image_filename} (含 {sum(len(cs) for cs in contours_out)} 个缺陷多边形)")
        counter += 1

    return counter



def process_background_full_image(args, logger, cancel_event=None):
    """处理单个背景整图（粘贴杂质并输出整图与 Segment 标签）"""
    (bg_idx, bg_path, repeat_idx, obj_images, edge_rate, paste_density, output_path, counter, label_format) = args

    _check_cancelled(cancel_event)
    bg_path_obj = Path(bg_path)
    logger(f"   正在处理背景图像: {bg_path_obj.name} (第 {bg_idx} 个，重复 {repeat_idx + 1})")

    bg_img, orig_mask_union, pasted_mask_union, orig_contours, pasted_contours = build_pasted_background(bg_path, obj_images, edge_rate, paste_density, logger)

    h, w = bg_img.shape[:2]
    all_contours = list(orig_contours) + list(pasted_contours)
    contours_out = [all_contours] if all_contours else []

    _check_cancelled(cancel_event)
    image_filename = f"{counter}.png"
    image_path = output_path / "source" / image_filename
    cv_imwrite(str(image_path), bg_img)

    label_filename = f"{counter}.aqlabel"
    label_path = output_path / "label" / label_filename
    if label_format == "detection":
        to_detection_label(str(label_path), contours_out, w, h)
    else:
        to_segment_label(str(label_path), contours_out, w, h)

    logger(f"      └─ 已生成: {image_filename} (含 {sum(len(cs) for cs in contours_out)} 个缺陷多边形)")
    counter += 1

    return counter

