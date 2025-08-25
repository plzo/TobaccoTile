import re
import os
import yaml
import sys
import cv2
import json
import time
import random
import shutil
import numpy as np
import copy
from shutil import copyfile
from shapely.geometry import Polygon, MultiPolygon, box
from multiprocessing import Pool, Manager
import label_pb2
from google.protobuf.any_pb2 import Any
from google.protobuf.wrappers_pb2 import StringValue


# 1. 加载数据
def get_dataset_files(dir, patterns):
    ans = []
    match_patterns = []
    for pattern_str in patterns:
        p = re.compile(pattern_str)  # r"2\-00.*\.bmp")
        match_patterns.append(p)
    for f in os.listdir(dir):
        for match_pattern in match_patterns:
            match = match_pattern.match(f)
            if match is not None:
                match_file = match.group()
                ans.append(os.path.join(dir, match_file))
    return ans

def load_dataset(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        bg_files = []
        obj_files = []
        ok_files = []
        config = yaml.load(f.read(), Loader=yaml.FullLoader)
        print("load data from: ", yaml_path)
        if "bg_dataset" in config:
            for dataset in config["bg_dataset"]:
                for dir, file_patterns in dataset.items():
                    bg_files.extend(get_dataset_files(dir, file_patterns))
        if "obj_dataset" in config:
            for dataset in config["obj_dataset"]:
                for dir, file_patterns in dataset.items():
                    obj_files.extend(get_dataset_files(dir, file_patterns))
        if "ok_dataset" in config:
            for dataset in config["ok_dataset"]:
                for dir, file_patterns in dataset.items():
                    ok_files.extend(get_dataset_files(dir, file_patterns))
        return bg_files, obj_files, ok_files

def load_label(label_file):
    label = label_pb2.Label()
    with open(label_file, "rb") as f:
        label.ParseFromString(f.read())
    return label

def save_label(dst_file, label):
    with open(dst_file, "wb") as f:
        f.write(label.SerializeToString())

def cv_imread(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)

def cv_imwrite(path, src):
    cv2.imencode(".png", src)[1].tofile(path)

def make_dirs(path):
    if not os.path.exists(path):
        try:
            os.makedirs(path)
        except:
            print("Error: fail to make dirs.")

# rect: [x, y, w, h]
def to_detection_label(save_path, rects, width, height, defect_name = "NG", type = "det"):
    label = label_pb2.Label()
    if type == "det":
        label.dataset_type = label_pb2.Label.DataSetType.Detection
    else:
        label.dataset_type = label_pb2.Label.DataSetType.Segment
    label.img_size.width = width
    label.img_size.height = height
    for rect in rects:
        region = label_pb2.Region()
        region.name = defect_name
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
        name_any.Pack(StringValue(value = "NG"))
        region.ext_info["name"].CopyFrom(name_any)
        label.regions.append(region)
    save_label(save_path, label)

def from_label(label_file):
    """
    从 label 文件读取 points 列表
    """
    label = load_label(label_file)
    points_list = []
    for region in label.regions:
        points = np.array([[p.x, p.y] for p in region.polygon.outer.points])
        points_list.append(points)
    return points_list

# def check_overlap_contours(contours1, contours2):
#     for contour1 in contours1:
#         contour1_points= contour1.reshape(-1, 2)
#         polygon1 = Polygon(contour1_points)
#         for contour2 in contours2:
#             contour2_points= contour2.reshape(-1, 2)
#             polygon2 = Polygon(contour2_points)
#             if polygon1.intersects(polygon2):
#                 return True
#     return False

def check_overlap_bounding_boxes(contours1, contours2):
    for contour1 in contours1:
        contour1_points = contour1.reshape(-1, 2)
        if len(contour1_points) < 3:
            continue
        # 获取外接矩形
        min_x1, min_y1, max_x1, max_y1 = Polygon(contour1_points).bounds
        bbox1 = box(min_x1, min_y1, max_x1, max_y1)

        for contour2 in contours2:
            contour2_points = contour2.reshape(-1, 2)
            if len(contour2_points) < 3:
                continue
            # 获取外接矩形
            min_x2, min_y2, max_x2, max_y2 = Polygon(contour2_points).bounds
            bbox2 = box(min_x2, min_y2, max_x2, max_y2)

            # 检查外接矩形是否相交
            if bbox1.intersects(bbox2):
                return True
    return False

def check_overlap_contours(contours1, contours2):
    for contour1 in contours1:
        contour1_points = contour1.reshape(-1, 2)
        if len(contour1_points) < 3:
            continue
        polygon1 = Polygon(contour1_points).buffer(0)  # 修复几何

        for contour2 in contours2:
            contour2_points = contour2.reshape(-1, 2)
            if len(contour2_points) < 3:
                continue
            polygon2 = Polygon(contour2_points).buffer(0)  # 修复几何

            if polygon1.intersects(polygon2):
                return True
    return False

def check_overlap(polygons, targets):
    for poly_obj in polygons:
        contours =poly_obj["contours"]
        # if check_overlap_contours(contours, targets):
        if check_overlap_bounding_boxes(contours, targets):
            return True
    return False

def fill_contours(image, contours):
    """
    根据contours的周围像素值填充image中的contours区域

    :param image: 输入图像 (numpy array)
    :param contours: 轮廓列表 (由 cv2.findContours 生成)
    :return: 填充后的图像 fill_image
    """
    # 创建与 image 同大小的掩码，初始为全零
    mask = np.zeros(image.shape[:2], dtype=np.uint8)

    # 在 mask 上绘制 contours，标记要填充的区域
    cv2.drawContours(mask, contours, -1, (255), thickness=cv2.FILLED)

    # 使用 OpenCV 的 inpaint 方法进行填充 (INPAINT_TELEA 或 INPAINT_NS)
    fill_image = cv2.inpaint(image, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    return fill_image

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
        merged = [False] * len(rects)
        
        for i in range(len(rects)):
            if merged[i]:
                continue
            rect1 = rects[i]
            merged_rect = list(rect1)
            
            for j in range(i + 1, len(rects)):
                if merged[j]:
                    continue
                rect2 = rects[j]
                
                # 计算两个矩形的最小距离
                # 水平方向的距离
                dx = max(rect1[0] - rect2[2], rect2[0] - rect1[2], 0)
                # 垂直方向的距离
                dy = max(rect1[1] - rect2[3], rect2[1] - rect1[3], 0)
                # 实际距离
                dist = max(dx, dy)
                
                # 检查两个矩形是否相交或距离小于distance
                if dist < distance:
                    # 合并两个矩形，取最小x1,y1和最大x2,y2
                    merged_rect[0] = min(merged_rect[0], rect2[0])
                    merged_rect[1] = min(merged_rect[1], rect2[1])
                    merged_rect[2] = max(merged_rect[2], rect2[2])
                    merged_rect[3] = max(merged_rect[3], rect2[3])
                    merged[j] = True
                    changed = True
            
            new_rects.append(tuple(merged_rect))
        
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

def process_background(args):
    """单个背景图的裁剪和杂质粘贴处理函数"""
    bg_file, label_file, obj_images, ok_images, bg_obj_images, bg_obj_labels, crop_height, overlap, source_dir, label_dir, start_idx, visual_big, big_source_dir, big_label_dir, ok_rate = args

    bg_image = cv_imread(bg_file)
    if bg_image is None:
        print(f"Failed to read background image: {bg_file}")
        return []

    bg_h, bg_w = bg_image.shape[:2]
    polygons = []  # 存储杂质粘贴后的 polygons 和对应的 mask
    # used_obj_files_global = []  # 用于记录整张背景图上的杂质路径
    info = {}
    sub_image_idx = start_idx

    paste_num = bg_h // 100  # 杂质粘贴数量
    pad_rate = 0.0  # 另一种方式，把杂质粘贴在边缘，效果不佳
    edge_rate = 0.2  # 把杂质粘贴到边缘的概率
    bg_obj_paste_rate = 0.5  # 包含边缘的杂质粘贴比例

    ok_paste_num = int(paste_num / ok_rate)  # 易过检烟草粘贴数量，默认等于杂质粘贴数量

    if label_file:
        points_list = from_label(label_file)
        for points in points_list:
            # 初始化全黑的 mask
            mask = np.zeros((bg_h, bg_w), dtype=np.uint8)
            # 确保 points 是 int 类型
            points = points.astype(np.int32)
            # 转换 points 为 contours 格式 (list of arrays)
            contours = [points]
            # 绘制多边形到 mask 上，将范围内填充为白色 (255)
            cv2.fillPoly(mask, contours, color=255)
            polygons.append({"mask": mask, "obj_file": "label", "contours": contours})

    # 如果本来背景上就有杂质，则粘贴的杂质减少，保证杂质密度均匀
    paste_num = max(0, paste_num - len(polygons))
    bg_obj_paste_num = int(paste_num * bg_obj_paste_rate)
    obj_paste_num = paste_num - bg_obj_paste_num
    # paste_num = int(max(0, paste_num - 0.5 * len(polygons)))  # 模拟exp10错误标签

    # 根据需求过滤某些杂质
    if False:
        filtered_polygons = []
        for poly_obj in polygons:
            contours = poly_obj["contours"]
            filtered_contours = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if (w < 30 and h < 30) or min(w, h) < 5:  # 过滤小杂质
                    bg_image = fill_contours(bg_image,[contour])
                    continue
                filtered_contours.append(contour)
            if len(filtered_contours) == 0:
                continue
            else:
                poly_obj["contours"] = filtered_contours
                filtered_polygons.append(poly_obj)
        polygons = filtered_polygons

    ok_polygons = copy.deepcopy(polygons)
    # 如果有过检烟草，随机粘贴烟草
    if ok_images:
        for _ in range(ok_paste_num):
            obj, obj_path = random.choice(ok_images)
            obj_h, obj_w = obj.shape[:2]
            # 生成随机位置
            max_x = bg_w - obj_w
            max_y = bg_h - obj_h
            if max_x <= 0 or max_y <= 0:
                continue

            # 计算透明区域的掩码
            alpha = obj[:, :, 3] / 255.0
            alpha_inv = 1.0 - alpha

            for _ in range(10):  # 尝试10次
                x = random.randint(int(-obj_w * pad_rate), max_x + int(obj_w * pad_rate))
                y = random.randint(int(-obj_h * pad_rate), max_y + int(obj_h * pad_rate))

                # 计算裁剪后的有效粘贴区域
                x_start = max(0, x)
                x_end = min(bg_w, x + obj_w)
                y_start = max(0, y)
                y_end = min(bg_h, y + obj_h)

                obj_x_start = max(0, -x)  # 如果x < 0，说明obj左侧超出，需要从obj的右侧裁剪
                obj_x_end = obj_x_start + (x_end - x_start)
                obj_y_start = max(0, -y)  # 如果y < 0，说明obj上侧超出，需要从obj的下侧裁剪
                obj_y_end = obj_y_start + (y_end - y_start)

                # 生成对应区域的mask
                mask = np.zeros((bg_h, bg_w), dtype=np.uint8)
                mask[y_start:y_end, x_start:x_end] = (alpha[obj_y_start:obj_y_end, obj_x_start:obj_x_end] > 0).astype(np.uint8) * 255
                contours, _x = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not check_overlap(ok_polygons, contours):
                    break  # 不相交，跳出循环
            else:
                continue  # 放弃当前烟草

            # 粘贴烟草到背景图片
            for c in range(3):
                bg_image[y_start:y_end, x_start:x_end, c] = (
                    alpha[obj_y_start:obj_y_end, obj_x_start:obj_x_end] * obj[obj_y_start:obj_y_end, obj_x_start:obj_x_end, c] +
                    alpha_inv[obj_y_start:obj_y_end, obj_x_start:obj_x_end] * bg_image[y_start:y_end, x_start:x_end, c]
                )

            ok_polygons.append({"mask": mask, "obj_file": obj_path, "contours": contours})

    if bg_obj_images and bg_obj_paste_num > 0:
        indices = list(range(len(bg_obj_images)))
        random.shuffle(indices)

        for idx in indices[:bg_obj_paste_num]:
            bg_obj_image, bg_obj_path = bg_obj_images[idx]
            label_file = bg_obj_labels[idx]
            obj_h, obj_w = bg_obj_image.shape[:2]

            max_x = bg_w - obj_w
            max_y = bg_h - obj_h
            if max_x <= 0 or max_y <= 0:
                continue

            for _ in range(10):
                x = random.randint(0, max_x)
                y = random.randint(0, max_y)

                # 用子图矩形区域构造矩形轮廓 contours
                rect_contour = np.array([
                    [[x, y]],
                    [[x + obj_w, y]],
                    [[x + obj_w, y + obj_h]],
                    [[x, y + obj_h]]
                ], dtype=np.int32)
                rect_contours = [rect_contour]

                # 从 label 文件读取 polygon，并平移坐标
                points_list = from_label(label_file)
                temp_mask = np.zeros((bg_h, bg_w), dtype=np.uint8)
                all_contours = []
                valid = True

                for points in points_list:
                    points = points.astype(np.int32)
                    offset_points = points + np.array([[x, y]])
                    contours = [offset_points]
                    mask = np.zeros((bg_h, bg_w), dtype=np.uint8)
                    cv2.fillPoly(mask, contours, color=255)
                    if check_overlap(polygons, rect_contours):
                        valid = False
                        break
                    temp_mask = cv2.bitwise_or(temp_mask, mask)
                    all_contours.append(offset_points)

                if valid:
                    break
            else:
                continue  # 放弃当前图像

            # 粘贴整个图像到背景
            x_start, x_end = x, x + obj_w
            y_start, y_end = y, y + obj_h
            bg_image[y_start:y_end, x_start:x_end] = bg_obj_image

            # 记录 mask 和 contour 信息
            polygons.append({
                "mask": temp_mask,
                "obj_file": bg_obj_path,
                "contours": rect_contours # 用all_contours则只判断子图内的polygon个后续粘贴的杂质不相交
            })
            # used_obj_files_global.append(label_file)

    # 如果有杂质，随机粘贴杂质
    if obj_images:
        for _ in range(obj_paste_num):
            obj, obj_path = random.choice(obj_images)
            obj_h, obj_w = obj.shape[:2]
            # 生成随机位置
            max_x = bg_w - obj_w
            max_y = bg_h - obj_h
            if max_x <= 0 or max_y <= 0:
                continue

            # 计算透明区域的掩码
            alpha = obj[:, :, 3] / 255.0
            alpha_inv = 1.0 - alpha

            for _ in range(10):  # 尝试10次
                rand_num = random.random()
                if rand_num < edge_rate / 2:
                    x = 0
                elif rand_num > 1.0 - edge_rate / 2:
                    x = max_x
                else:
                    x = random.randint(int(-obj_w * pad_rate), max_x + int(obj_w * pad_rate))
                y = random.randint(int(-obj_h * pad_rate), max_y + int(obj_h * pad_rate))

                # 计算裁剪后的有效粘贴区域
                x_start = max(0, x)
                x_end = min(bg_w, x + obj_w)
                y_start = max(0, y)
                y_end = min(bg_h, y + obj_h)

                obj_x_start = max(0, -x)  # 如果x < 0，说明obj左侧超出，需要从obj的右侧裁剪
                obj_x_end = obj_x_start + (x_end - x_start)
                obj_y_start = max(0, -y)  # 如果y < 0，说明obj上侧超出，需要从obj的下侧裁剪
                obj_y_end = obj_y_start + (y_end - y_start)

                # 生成对应区域的mask
                mask = np.zeros((bg_h, bg_w), dtype=np.uint8)
                mask[y_start:y_end, x_start:x_end] = (alpha[obj_y_start:obj_y_end, obj_x_start:obj_x_end] > 0).astype(np.uint8) * 255
                contours, _x = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not check_overlap(polygons, contours):
                    break  # 不相交，跳出循环
            else:
                continue  # 放弃当前烟草

            # 粘贴烟草到背景图片
            for c in range(3):
                bg_image[y_start:y_end, x_start:x_end, c] = (
                    alpha[obj_y_start:obj_y_end, obj_x_start:obj_x_end] * obj[obj_y_start:obj_y_end, obj_x_start:obj_x_end, c] +
                    alpha_inv[obj_y_start:obj_y_end, obj_x_start:obj_x_end] * bg_image[y_start:y_end, x_start:x_end, c]
                )

            polygons.append({"mask": mask, "obj_file": obj_path, "contours": contours})
            # used_obj_files_global.append(obj_path)

    # 如果 visual_big=True，保存当前粘贴了杂质的整张背景图及标签
    if visual_big:
        big_image_name = os.path.basename(bg_file)
        big_image_path = os.path.join(big_source_dir, big_image_name)
        cv_imwrite(big_image_path, bg_image)

        # 根据所有杂质的 mask 生成 rect 标签
        big_rects = []
        for poly_obj in polygons:
            mask = poly_obj["mask"]
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # contours = poly_obj["contours"]
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                big_rects.append([x, y, w, h])

        big_label_path = os.path.join(big_label_dir, f"{os.path.splitext(big_image_name)[0]}.aqlabel")
        to_detection_label(big_label_path, big_rects, bg_w, bg_h)

    # 从背景图片裁剪子图
    start_row = 0
    while start_row + crop_height <= bg_h:
        sub_image = bg_image[start_row:start_row + crop_height, :, :]
        sub_polygons = []
        sub_used_obj_files = []  # 当前子图上的杂质路径

        for poly_obj in polygons:
            mask = poly_obj["mask"]
            obj_file = poly_obj["obj_file"]

            # 裁剪 mask 对应的区域
            sub_mask = mask[start_row:start_row + crop_height, :]
            # 如果裁剪区域中存在非零值，计算 bounding rect
            if np.any(sub_mask > 0):
                contours, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    x, y, w, h = cv2.boundingRect(contour)
                    if ((y + h == crop_height or y == 0) and h < 15) or (w < 4 and h < 4):  # 去除边界上小于15的杂质标注
                        sub_image = fill_contours(sub_image,[contour])
                        continue
                    sub_polygons.append([x, y, w, h])
                    sub_used_obj_files.append(obj_file)

        # 保存子图和 label
        sub_image_name = f"{sub_image_idx}.png"
        sub_image_path = os.path.join(source_dir, sub_image_name)
        cv_imwrite(sub_image_path, sub_image)

        sub_polygons = merge_polygons(sub_polygons)
        label_path = os.path.join(label_dir, f"{sub_image_idx}.aqlabel")
        to_detection_label(label_path, sub_polygons, bg_w, crop_height)

        # 记录信息
        if bg_file not in info:
            info[bg_file] = {}
        info[bg_file][sub_image_name] = {
            "start_row": start_row,
            "obj_files": sub_used_obj_files,  # 当前子图实际使用的杂质路径
            "sub_image": sub_image_path
        }

        sub_image_idx += 1
        start_row += crop_height - overlap
    print(f"success to process background image: {bg_file}")
    return info

# 获取当前文件夹下的最大索引
def get_max_index(directory):
    existing_files = os.listdir(directory)
    indices = [int(os.path.splitext(f)[0]) for f in existing_files if f.split(".")[0].isdigit()]
    return max(indices, default=0)

def crop_data(bg_files, crop_height, overlap, out_path, obj_files=[], ok_files=[], label_files = [], bg_obj_files = [], bg_obj_labels = [], ok_rate = 1.0, visual_big=False, num_workers=2):
    print(f"Start crop data...")
    """
    背景裁剪和杂质粘贴函数，支持多进程加速。
    """
    if not os.path.exists(out_path):
        os.makedirs(out_path)

    source_dir = os.path.join(out_path, "source")
    label_dir = os.path.join(out_path, "label")
    if not os.path.exists(source_dir):
        os.makedirs(source_dir)
    if not os.path.exists(label_dir):
        os.makedirs(label_dir)

    # 如果需要保存粘贴了杂质的整图及标签
    if visual_big:
        big_source_dir = os.path.join(out_path, "big/source")
        big_label_dir = os.path.join(out_path, "big/label")
        os.makedirs(big_source_dir, exist_ok=True)
        os.makedirs(big_label_dir, exist_ok=True)
    else:
        big_source_dir = big_label_dir = None

    # 加载杂质图片
    obj_images = []
    ok_images = []
    bg_obj_images = []
    if obj_files:
        for obj_file in obj_files:
            obj = cv_imread(obj_file)  # 带透明通道
            if obj is not None:
                obj_images.append((obj, obj_file))  # 存储图片及其路径

    if ok_files:
        for ok_file in ok_files:
            ok_image = cv_imread(ok_file)  # 带透明通道
            if ok_image is not None:
                ok_images.append((ok_image, ok_file))  # 存储图片及其路径

    if bg_obj_files:
        for one_path in bg_obj_files:
            one_image = cv_imread(one_path)  # 带透明通道
            if one_image is not None:
                bg_obj_images.append((one_image, one_path))  # 存储图片及其路径

    base_idx = get_max_index(source_dir) + 1
    num_files = len(bg_files)
    list_indices_per_process = []  # 为每个进程分配的索引范围步长
    list_indices_per_process.append(0)

    for bg_file in bg_files:
        bg_image = cv_imread(bg_file)
        bg_h, bg_w = bg_image.shape[:2]
        # indices_per_process = int(bg_h / (crop_height - overlap) - 1)
        indices_per_process = int((bg_h - crop_height) / (crop_height - overlap)) + 1
        list_indices_per_process.append(list_indices_per_process[-1] + indices_per_process)
    list_indices_per_process.pop()
    # print(list_indices_per_process)

    # 获取label_files
    label_map = {os.path.splitext(os.path.basename(f))[0]: f for f in label_files}
    label_files = []
    for i, bg_file in enumerate(bg_files):
        label_file = label_map.get(os.path.splitext(os.path.basename(bg_file))[0], None)
        label_files.append(label_file)

    # 准备多进程参数
    args_list = [
        (
            bg_files[i], label_files[i], obj_images, ok_images, bg_obj_images, bg_obj_labels, crop_height, overlap, source_dir, label_dir,
            base_idx + list_indices_per_process[i], visual_big, big_source_dir, big_label_dir, ok_rate
        )
        for i in range(num_files)
    ]

    # 使用多进程处理
    with Pool(num_workers) as pool:
        all_info = pool.map(process_background, args_list)

    # 保存 info.json
    info_path = os.path.join(out_path, "info.json")
    existing_info = {}
    if os.path.exists(info_path):
        with open(info_path, 'r', encoding='utf-8') as f:
            existing_info = json.load(f)
    for info in all_info:
        existing_info.update(info)

    with open(info_path, 'w', encoding='UTF-8') as f:
        json.dump(existing_info, f, indent=4, ensure_ascii=False)

def read_json(path):
	json_data = open(path, 'r', encoding='UTF-8')
	dict_data = json.load(json_data)
	return dict_data

def write_json(path, dict_data):
	json.dump(dict_data, open(path, 'w',encoding='UTF-8'),ensure_ascii=False)

def copy_images_with_index(src_dir, dst_dir, n):
    print(f"Start copy data from path: {src_dir}")
    """
    将 `src_dir/source` 下的图片和 `src_dir/label` 下的标签复制 n 份到 `dst_dir/source` 和 `dst_dir/label`。
    新文件名称从 `dst_dir/source` 目录下文件名的最大 index + 1 开始，依次递增。

    Args:
        src_dir (str): 源目录路径，包含 `source` 和 `label` 子目录。
        dst_dir (str): 目标目录路径，包含 `source` 和 `label` 子目录。
        n (int): 每个文件需要复制的次数。
    """
    # 创建目标目录
    dst_source_dir = os.path.join(dst_dir, "source")
    dst_label_dir = os.path.join(dst_dir, "label")
    os.makedirs(dst_source_dir, exist_ok=True)
    os.makedirs(dst_label_dir, exist_ok=True)

    # 获取目标目录下现有文件名的最大 index
    max_index = get_max_index(dst_source_dir)

    # 遍历源目录下的文件
    src_source_dir = os.path.join(src_dir, "source")
    src_label_dir = os.path.join(src_dir, "label")

    source_files = sorted(os.listdir(src_source_dir))
    label_files = sorted(os.listdir(src_label_dir))

    # 检查源文件是否匹配
    if len(source_files) != len(label_files):
        raise ValueError("The number of source images and labels in the source directory do not match.")

    for src_idx, (source_file, label_file) in enumerate(zip(source_files, label_files)):
        source_file_path = os.path.join(src_source_dir, source_file)
        label_file_path = os.path.join(src_label_dir, label_file)

        # 确保源文件存在
        if not os.path.isfile(source_file_path) or not os.path.isfile(label_file_path):
            print(f"Skipping unmatched files: {source_file} or {label_file} not found.")
            continue

        # 将文件复制 n 份
        for i in range(n):
            new_index = max_index + 1 + src_idx * n + i
            new_source_name = f"{new_index}{os.path.splitext(source_file)[1]}"
            new_label_name = f"{new_index}{os.path.splitext(label_file)[1]}"

            dst_source_path = os.path.join(dst_source_dir, new_source_name)
            dst_label_path = os.path.join(dst_label_dir, new_label_name)

            shutil.copy(source_file_path, dst_source_path)
            shutil.copy(label_file_path, dst_label_path)

            # print(f"Copied {source_file} to {new_source_name}, and {label_file} to {new_label_name}")
    print(f"Success copy data from path: {src_dir}")


def generate_project(data_path, epoch, batch_size = 8, gpu_num = 2, image_height = 60, model_version = 108):
    make_dirs(data_path + '/label')
    make_dirs(data_path + '/source')
    make_dirs(data_path + '/model/V1')
    make_dirs(data_path + '/test_result')

    info_path = data_path + '/dataset_info.json'
    task_path = data_path + '/task.json'
    train_path = data_path + '/model/train.json'
    test_path = data_path + '/model/test.json'
    copyfile('json/dataset_info.json', info_path)
    copyfile('json/task.json', task_path)
    copyfile('json/train.json', train_path)
    copyfile('json/test.json', test_path)

    base_idx = get_max_index(data_path + '/source')

    task_data = read_json(task_path)
    task_data['blur_idxs']['value'] = '1~' + str(max(base_idx, 1))
    task_data['model_version']['value'] = 'V1'
    task_data['root_path']['value'] = data_path
    write_json(task_path, task_data)

    train_data = read_json(train_path)
    train_data['g_common']['value']['epoch']['value'] = epoch
    train_data['g_common']['value']['batch_size']['value'] = batch_size
    train_data['g_common']['value']['gpu_num']['value'] = gpu_num
    train_data['image_input_param']['value']['image_height']['value'] = image_height
    train_data['model_param']['value']['model_version']['value'] = model_version
    write_json(train_path, train_data)

    print(f"Success generate project to path: {data_path}")


def combine_points(rectangles, distance=3):
    """
    将相邻的矩形（矩形多边形）合并为更大的多边形。
    :param rectangles: 矩形顶点列表的列表，例如 [[(x1, y1), (x2, y2), ...], ...]
    :param distance: 合并阈值（两个矩形边界之间的最小距离）。
    :return: 合并后的多边形列表。
    """
    # 将矩形转换为 (minx, miny, maxx, maxy) 格式的边界框
    bounding_boxes = [
        (min([p[0] for p in rect]), min([p[1] for p in rect]),
         max([p[0] for p in rect]), max([p[1] for p in rect]))
        for rect in rectangles
    ]

    # 初始化结果列表和标记矩形是否已处理的布尔数组
    merged_boxes = []
    processed = np.zeros(len(bounding_boxes), dtype=bool)

    for i, box1 in enumerate(bounding_boxes):
        if processed[i]:
            continue

        # 初始化当前合并的边界框
        minx1, miny1, maxx1, maxy1 = box1
        merged = True

        while merged:
            merged = False
            for j, box2 in enumerate(bounding_boxes):
                if processed[j] or i == j:
                    continue

                minx2, miny2, maxx2, maxy2 = box2

                # 检查是否可以合并（扩展后的边界框是否相交）
                if (
                    minx1 - distance <= maxx2 and maxx1 + distance >= minx2 and
                    miny1 - distance <= maxy2 and maxy1 + distance >= miny2
                ):
                    # 合并两个边界框
                    minx1 = min(minx1, minx2)
                    miny1 = min(miny1, miny2)
                    maxx1 = max(maxx1, maxx2)
                    maxy1 = max(maxy1, maxy2)
                    processed[j] = True
                    merged = True

        # 将合并后的边界框添加到结果中
        processed[i] = True
        merged_boxes.append((minx1, miny1, maxx1, maxy1))

    # 将合并后的边界框转换为矩形多边形
    result_polygons = [
        Polygon([(minx, miny), (minx, maxy), (maxx, maxy), (maxx, miny)])
        for minx, miny, maxx, maxy in merged_boxes
    ]

    return result_polygons

def get_unique_filename(path):
    """
    返回一个唯一的文件名。如果文件不存在，返回原路径；
    如果存在，则在文件名后添加递增的数字（如 (1), (2) 等）。
    
    参数:
        path (str): 文件路径
        
    返回:
        str: 唯一的文件路径
    """
    if not os.path.exists(path):
        return path
    
    # 分离文件名和扩展名
    base, ext = os.path.splitext(path)
    counter = 1
    
    # 循环直到找到一个不存在的文件名
    while True:
        new_path = f"{base} ({counter}){ext}"
        if not os.path.exists(new_path):
            return new_path
        counter += 1

def evaluation(info, gt_dir, pre_dir, out_dir, log_info, log_file, overlap=30, visual_local=False, visual_all=False):
    # 加载 JSON 信息
    with open(info, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 创建输出目录
    os.makedirs(out_dir, exist_ok=True)
    if visual_local:
        for sub_dir in ["over_detect", "miss_detect", "correct_detect"]:
            os.makedirs(os.path.join(out_dir, sub_dir), exist_ok=True)
    if visual_all:
        os.makedirs(os.path.join(out_dir, "big/source"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "big/test_result1"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "big/test_result2"), exist_ok=True)

    # 定义统计变量
    over_detect_count = 0
    miss_detect_count = 0
    correct_detect_count = 0
    sample_num = len(data.items())

    # 通用裁剪函数
    def crop_and_save(image, bounds, padding, save_path):
        minx, miny, maxx, maxy = bounds
        minx = max(int(minx) - padding, 0)
        miny = max(int(miny) - padding, 0)
        maxx = min(int(maxx) + padding, image.shape[1])
        maxy = min(int(maxy) + padding, image.shape[0])
        cropped_image = image[miny:maxy, minx:maxx]
        cv2.imwrite(save_path, cropped_image)

    with open(log_file, 'a', encoding='utf-8') as log:
        log.write(f"\n备注信息: {log_info}\n")
        log.write(f"label路径: {gt_dir}\n")
        log.write(f"predict路径: {pre_dir}\n")
        log.write(f"可视化结果路径: {out_dir}\n")

        for original_image, sub_images in data.items():
            print(f"Sample num leave: {sample_num}")
            sample_num -= 1
            # 拼接原始图像
            sub_images_sorted = sorted(sub_images.items(), key=lambda x: x[1]['start_row'])
            if visual_local or visual_all:
                sub_image_shape = cv2.imread(sub_images_sorted[0][1]['sub_image']).shape
                restored_height = (sub_image_shape[0] - overlap) * len(sub_images_sorted) + overlap
                original_image_restored = np.zeros((restored_height, sub_image_shape[1], 3), dtype=np.uint8)

            gt_results, pre_results = [], []

            for sub_image_name, details in sub_images_sorted:
                start_row = details['start_row']
                if visual_local or visual_all:
                    sub_image = cv2.imread(details['sub_image'])
                    original_image_restored[start_row:start_row + sub_image.shape[0], :, :] = sub_image

                # 读取 GT 和预测文件
                for folder, result_list in [(gt_dir, gt_results), (pre_dir, pre_results)]:
                    label_file = os.path.join(folder, f"{os.path.splitext(sub_image_name)[0]}.aqlabel")
                    if os.path.exists(label_file):
                        points = from_label(label_file)
                        result_list.extend(
                            [Polygon([(x, y + start_row) for x, y in pts]) for pts in points]
                        )

            # 合并相邻结果
            gt_results_combined = combine_points([list(poly.exterior.coords) for poly in gt_results])
            pre_results_combined = combine_points([list(poly.exterior.coords) for poly in pre_results])

            # 绘制多边形
            def draw_polygons(polygons, color):
                for poly in polygons:
                    if isinstance(poly, MultiPolygon):
                        for geom in poly.geoms:
                            coords = np.array(list(geom.exterior.coords), dtype=np.int32).reshape(-1, 1, 2)
                            cv2.polylines(original_image_restored, [coords], True, color, 2)
                    elif isinstance(poly, Polygon):
                        coords = np.array(list(poly.exterior.coords), dtype=np.int32).reshape(-1, 1, 2)
                        cv2.polylines(original_image_restored, [coords], True, color, 2)

            if visual_local or visual_all:
                draw_polygons(gt_results_combined, (0, 255, 0))  # 绿色绘制 GT
                draw_polygons(pre_results_combined, (255, 0, 0))  # 红色绘制预测

            # 比较 GT 和预测结果
            for gt_poly in gt_results_combined:
                found = False
                for pre_poly in pre_results_combined:
                    if gt_poly.intersects(pre_poly):
                        found = True
                        correct_detect_count += 1
                        if visual_local:
                            # 裁剪局部图像
                            minx, miny, maxx, maxy = gt_poly.union(pre_poly).bounds
                            minx = max(int(minx) - 20, 0)
                            miny = max(int(miny) - 20, 0)
                            maxx = min(int(maxx) + 20, original_image_restored.shape[1])
                            maxy = min(int(maxy) + 20, original_image_restored.shape[0])
                            cropped_image = original_image_restored[miny:maxy, minx:maxx]
                            correct_image_path = os.path.join(out_dir, "correct_detect",
                                                              f"{os.path.splitext(os.path.basename(original_image))[0]}_{correct_detect_count}.png")
                            cv2.imwrite(correct_image_path, cropped_image)
                        break
                if not found:
                    miss_detect_count += 1
                    if visual_local:
                        # 裁剪局部图像
                        minx, miny, maxx, maxy = gt_poly.bounds
                        minx = max(int(minx) - 20, 0)
                        miny = max(int(miny) - 20, 0)
                        maxx = min(int(maxx) + 20, original_image_restored.shape[1])
                        maxy = min(int(maxy) + 20, original_image_restored.shape[0])
                        cropped_image = original_image_restored[miny:maxy, minx:maxx]
                        miss_image_path = os.path.join(out_dir, "miss_detect",
                                                       f"{os.path.splitext(os.path.basename(original_image))[0]}_{miss_detect_count}.png")
                        cv2.imwrite(miss_image_path, cropped_image)

            for pre_poly in pre_results_combined:
                found = False
                for gt_poly in gt_results_combined:
                    if pre_poly.intersects(gt_poly):
                        found = True
                        break
                if not found:
                    over_detect_count += 1
                    if visual_local:
                        # 裁剪局部图像
                        minx, miny, maxx, maxy = pre_poly.bounds
                        minx = max(int(minx) - 20, 0)
                        miny = max(int(miny) - 20, 0)
                        maxx = min(int(maxx) + 20, original_image_restored.shape[1])
                        maxy = min(int(maxy) + 20, original_image_restored.shape[0])
                        cropped_image = original_image_restored[miny:maxy, minx:maxx]
                        over_image_path = os.path.join(out_dir, "over_detect",
                                                       f"{os.path.splitext(os.path.basename(original_image))[0]}_{over_detect_count}.png")
                        cv2.imwrite(over_image_path, cropped_image)

            # 保存可视化结果
            if visual_all:
                # 保存image
                all_image_path = get_unique_filename(os.path.join(out_dir, "big/source", os.path.basename(original_image)))
                cv2.imwrite(all_image_path, original_image_restored)
                # 保存结果label
                all_label_path1 = get_unique_filename(os.path.join(out_dir, "big/test_result1", os.path.splitext(os.path.basename(original_image))[0] + ".aqlabel"))
                all_label_path2 = get_unique_filename(os.path.join(out_dir, "big/test_result2", os.path.splitext(os.path.basename(original_image))[0] + ".aqlabel"))
                rects = [
                    [int(poly.bounds[0]), int(poly.bounds[1]), int(poly.bounds[2] - poly.bounds[0]), int(poly.bounds[3] - poly.bounds[1])]
                    for poly in pre_results_combined
                ]
                big_h, big_w = original_image_restored.shape[:2]
                to_detection_label(all_label_path1, rects, big_w, big_h)
                to_detection_label(all_label_path2, rects, big_w, big_h, type = "seg")

        # 写入统计结果到日志
        log.write(f"正确检出: {correct_detect_count}\n")
        log.write(f"过检: {over_detect_count}\n")
        log.write(f"漏检: {miss_detect_count}\n")
        print(f"正确检出: {correct_detect_count}, 过检: {over_detect_count}, 漏检: {miss_detect_count}")


def get_all_files(dir_path):
    if not os.path.isdir(dir_path):
        raise ValueError(f"{dir_path} 不是一个有效的目录")
    # 获取目录下的所有文件路径
    file_paths = [
        os.path.join(root, file)
        for root, _, files in os.walk(dir_path)
        for file in files
    ]

    return file_paths

def check_file_same(dir1, dir2):
    """
    检查两个文件夹下的文件名称是否能一一对应（忽略文件后缀）。
    """
    if not os.path.exists(dir1) or not os.path.exists(dir2):
        return False
    # 获取两个文件夹下的文件名（去掉后缀）
    files1 = sorted([os.path.splitext(f)[0] for f in os.listdir(dir1)])
    files2 = sorted([os.path.splitext(f)[0] for f in os.listdir(dir2)])

    # 检查文件名是否一致
    return files1 == files2

def check_exist(dir1, dir2):
    count = 0  # 初始化轮数计数器
    while True:
        count += 1  # 每轮循环递增计数
        sys.stdout.write(f"\rCondition not met, checking again.. {count} times")  # 覆盖同一行输出
        sys.stdout.flush()

        if check_file_same(dir1, dir2):
            print(f"\nCondition met after {count} rounds, executing task...")  # 换行输出完成信息
            break  # 任务执行完毕后退出循环
        else:
            time.sleep(5)  # 每隔5秒检查一次

def append_to_file(file_path, text_to_append):
    try:
        # 打开文件，如果文件存在则以追加模式打开，否则会创建新文件
        with open(file_path, 'a', encoding='utf-8') as file:
            file.write(text_to_append + '\n')  # 在字符串后添加换行符
        print(f"Text has been successfully appended to {file_path}")
        return True
    except Exception as e:
        print(f"An error occurred: {e}")
        return False

def find_bounding_box(alpha_channel):
    """找到非透明区域（杂质）的边界框 (xmin, ymin, xmax, ymax)"""
    coords = np.column_stack(np.where(alpha_channel > 0))
    if coords.size == 0:
        return None  # 如果图像完全透明，返回 None
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    return x_min, y_min, x_max, y_max

def extract_foreground(alpha):
    """提取非透明部分的二值化 mask"""
    return (alpha > 0).astype(np.uint8)

def check_valid_segment(segment_alpha, limit_w, limit_h):
    """检查裁剪出的杂质部分是否满足大小要求"""
    mask = extract_foreground(segment_alpha)
    coords = np.column_stack(np.where(mask > 0))
    if coords.size == 0:
        return False  # 片段全透明
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    impurity_w = x_max - x_min + 1
    impurity_h = y_max - y_min + 1
    return impurity_w >= limit_w and impurity_h >= limit_h

def generate_random_splits(start, end, num_splits, min_size):
    """在保证 `num_splits` 份的情况下，随机选取分割点"""
    if num_splits <= 1:
        return [start, end]

    # 均匀划分，并在每段内部微调随机偏移量
    segment_size = (end - start) // num_splits
    split_positions = [start]

    for i in range(1, num_splits):
        base_pos = start + i * segment_size
        rand_offset = random.randint(-segment_size // 4, segment_size // 4)  # 控制在±1/4 segment_size 以内
        split_positions.append(min(max(base_pos + rand_offset, start + i * min_size), end - (num_splits - i) * min_size))

    split_positions.append(end)
    return sorted(split_positions)

def split_and_save_images(dir, limit_w, limit_h, out_dir):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    for filename in os.listdir(dir):
        if not filename.lower().endswith(".png"):
            continue

        img_path = os.path.join(dir, filename)
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)  # 读取 PNG 图像（包含透明通道）

        if img is None or img.shape[2] < 4:
            print(f"跳过无效图片: {img_path}")
            continue

        h, w = img.shape[:2]
        alpha = img[:, :, 3]  # 提取 Alpha 通道
        bbox = find_bounding_box(alpha)

        if bbox is None:
            print(f"图片全透明，跳过: {filename}")
            continue

        x_min, y_min, x_max, y_max = bbox
        impurity_w = x_max - x_min + 1
        impurity_h = y_max - y_min + 1

        # **决定是否切割宽度和高度**
        if impurity_w < limit_w:
            num_w = 1  # 不在w方向切割
        else:
            num_w = max(1, impurity_w // limit_w)

        if impurity_h < limit_h:
            num_h = 1  # 不在h方向切割
        else:
            num_h = max(1, impurity_h // limit_h)

        # **如果 w 和 h 都小于限制，则直接保存整张杂质区域**
        if num_w == 1 and num_h == 1:
            out_path = os.path.join(out_dir, filename)
            cv2.imwrite(out_path, img)
            continue

        # 生成随机切割点
        split_x_positions = generate_random_splits(x_min, x_max + 1, num_w, limit_w)
        split_y_positions = generate_random_splits(y_min, y_max + 1, num_h, limit_h)

        check_limit_w = limit_w
        check_limit_h = limit_h

        if impurity_w < limit_w:
            check_limit_w = 1

        if impurity_h < limit_h:
            check_limit_h = 1

        index = 1
        previous_segment = None  # 记录上一块未保存的部分

        for i in range(len(split_y_positions) - 1):
            for j in range(len(split_x_positions) - 1):
                start_x, end_x = split_x_positions[j], split_x_positions[j + 1]
                start_y, end_y = split_y_positions[i], split_y_positions[i + 1]

                cropped_img = img[start_y:end_y, start_x:end_x]
                cropped_alpha = cropped_img[:, :, 3]

                # 计算当前块的杂质尺寸
                if not check_valid_segment(cropped_alpha, check_limit_w, check_limit_h):
                    # **如果杂质太小，合并到 previous_segment**
                    if previous_segment is None:
                        previous_segment = cropped_img
                    else:
                        # **确保拼接前的形状匹配**
                        if previous_segment.shape[0] == cropped_img.shape[0]:  # 高度相同，拼接宽度
                            previous_segment = np.concatenate((previous_segment, cropped_img), axis=1)
                        elif previous_segment.shape[1] == cropped_img.shape[1]:  # 宽度相同，拼接高度
                            previous_segment = np.concatenate((previous_segment, cropped_img), axis=0)
                        else:
                            print(f"跳过无法拼接的块: {filename}_{index}")
                            continue
                    continue  # 跳过当前块，不单独保存

                # **如果 previous_segment 存在，则保存合并后的部分**
                if previous_segment is not None:
                    out_filename = f"{os.path.splitext(filename)[0]}_{index}.png"
                    out_path = os.path.join(out_dir, out_filename)
                    cv2.imwrite(out_path, previous_segment)
                    index += 1
                    previous_segment = None  # 清空

                # **保存当前有效块**
                out_filename = f"{os.path.splitext(filename)[0]}_{index}.png"
                out_path = os.path.join(out_dir, out_filename)
                cv2.imwrite(out_path, cropped_img)
                index += 1

        # **如果 previous_segment 仍未保存，则最终输出**
        if previous_segment is not None:
            out_filename = f"{os.path.splitext(filename)[0]}_{index}.png"
            out_path = os.path.join(out_dir, out_filename)
            cv2.imwrite(out_path, previous_segment)

def eval_simple(exp_name, model_version = "v1", pre_dir = "", test_path = "H:/yang.xie/works/tobacco/exps0507/exp0_gt66"):
    log_info = "测试：" + exp_name
    gt_dir = test_path + "/label"
    if pre_dir == "":
        pre_dir = test_path + "/" + exp_name + "_" + model_version
    check_exist(gt_dir, pre_dir)
    evaluation(
        info = test_path + "/info.json",
        gt_dir = gt_dir,
        pre_dir = pre_dir,
        out_dir = test_path + "/visual/" + exp_name + "_" + model_version,
        log_info = log_info,
        log_file = log_file,
        overlap=30,
        visual_local=True,
        visual_all=True
    )

def check_and_get_file_pairs(src_dir):
    """
    检查源目录下是否有source和label文件夹，并验证文件是否一一对应（名称相同，后缀可不同）
    
    参数:
        src_dir (str): 源目录路径
        
    返回:
        tuple: (source_list, label_list) 包含对应文件路径的两个列表
        如果检查不通过则返回None
    """
    # 检查source和label文件夹是否存在
    source_dir = os.path.join(src_dir, 'source')
    label_dir = os.path.join(src_dir, 'label')
    
    if not (os.path.exists(source_dir) and os.path.exists(label_dir)):
        print("Error: 'source' or 'label' folder is missing in the source directory")
        return None
    
    # 获取文件名（不带后缀）的集合
    def get_basename_no_ext(file_list):
        return {os.path.splitext(f)[0] for f in file_list}
    
    source_files = [f for f in os.listdir(source_dir) if os.path.isfile(os.path.join(source_dir, f))]
    label_files = [f for f in os.listdir(label_dir) if os.path.isfile(os.path.join(label_dir, f))]
    
    source_names = get_basename_no_ext(source_files)
    label_names = get_basename_no_ext(label_files)
    
    # 检查文件数量是否相同
    if len(source_names) != len(label_names):
        print("Error: Number of files in 'source' and 'label' folders don't match")
        return None
    
    # 检查文件名是否一一对应（不比较后缀）
    if source_names != label_names:
        print("Error: File names (without extension) in 'source' and 'label' folders don't match")
        return None
    
    # 构建文件名到完整路径的映射（以便正确配对）
    source_map = {os.path.splitext(f)[0]: os.path.join(source_dir, f) for f in source_files}
    label_map = {os.path.splitext(f)[0]: os.path.join(label_dir, f) for f in label_files}
    
    # 按排序后的文件名生成对应的路径列表
    sorted_names = sorted(source_names)
    source_list = [source_map[name] for name in sorted_names]
    label_list = [label_map[name] for name in sorted_names]
    
    return source_list, label_list

def gen_simple(yaml_path, exp_name, log_info = "", copy_time = 5, epoch = 10, label_path = "", bg_obj_path = "", ok_rate = 1.0, model_version = 108, crop_height = 60, overlap = 30):
    out_path = "H:/yang.xie/works/tobacco/exps0507/" + exp_name
    log_file = "H:/yang.xie/works/tobacco/exps0507/log.txt"
    if log_info == "":
        log_info = yaml_path
    append_to_file(log_file, log_info)
    bg_files, obj_files, ok_files = load_dataset(yaml_path)
    if label_path != "":
        label_files = get_all_files(label_path)
    else:
        label_files = []

    if bg_obj_path != "":
        bg_obj_files, bg_obj_labels = check_and_get_file_pairs(bg_obj_path)
    else:
        bg_obj_files = []
        bg_obj_labels = []

    for i in range(copy_time):
        crop_data(bg_files, crop_height = crop_height, overlap = overlap, out_path = out_path, obj_files = obj_files, ok_files = ok_files, label_files = label_files, bg_obj_files = bg_obj_files, bg_obj_labels = bg_obj_labels, ok_rate = ok_rate, visual_big=False, num_workers=8)
        print("copy times: ", i)
    generate_project(out_path, epoch, batch_size = 8, image_height = crop_height, model_version = model_version)

if __name__ == "__main__":
    # 示例调用
    # input_dir = r"F:\yang.xie\works\tobacco\data\zazhiku-mutou2\source"
    # output_dir = r"F:\yang.xie\works\tobacco\data\zazhiku-mutou2_crop"
    # split_and_save_images(input_dir, 40, 40, output_dir)
    # real_dir = 'D:/yang.xie/works/tobacco/宝山数据/真实杂质及标注'
    log_file = "H:/yang.xie/works/tobacco/exps0507/log.txt"

    epoch = 5
    repeat_time = 3
    overlap = 30
    crop_height = 60
    model_version = 110

    # bg_obj_path = r"H:\yang.xie\works\tobacco\exps0507\杂质子图\Segment_0"
    # gen_simple("yaml/exps0507-exp2.yaml", "exp4", "平衡杂质库，增加带背景杂质，使用所有背景。图像高度120。重复exp2.", repeat_time, epoch, bg_obj_path = bg_obj_path, model_version = model_version, crop_height = crop_height, overlap = overlap)

    # eval_simple("exps0507_exp1", "v5")
    # eval_simple("exps0507_exp1", "v4")

    eval_simple("exps0507_exp3", "110-0.1-epoch10", test_path = "H:/yang.xie/works/tobacco/exps0507/01_guojian_120")
    eval_simple("exps0507_exp3", "110-0.1-epoch10", test_path = "H:/yang.xie/works/tobacco/exps0507/02_zazhi_120")
    eval_simple("exps0507_exp3", "110-0.1-epoch10", test_path = "H:/yang.xie/works/tobacco/exps0507/exp0_gt66_120")

    # eval_simple("yuxi_shengchan", "v1", test_path = "H:/yang.xie/works/tobacco/exps0507/01_guojian")
    # eval_simple("yuxi_shengchan", "v1", test_path = "H:/yang.xie/works/tobacco/exps0507/02_zazhi")

    # bg_obj_path = r"H:\yang.xie\works\tobacco\exps0507\杂质子图\Segment_0"
    # gen_simple("yaml/exps0507-exp2.yaml", "exp2", "平衡杂质库，增加带背景杂质，使用所有背景，增加烟头。", 3, 5, bg_obj_path = bg_obj_path)


    # models = ["01_20241128_exp11", "02_V37", "04_zuiyou_liu"]
    # models = ["v1"]
    # for model in models:
        # eval_simple("exps0507_exp2", model, test_path = "H:/yang.xie/works/tobacco/exps0507/01_guojian")
        # eval_simple("exps0507_exp3", model, test_path = "H:/yang.xie/works/tobacco/exps0507/02_zazhi")
        # eval_simple("exps0507_exp2", model)


    # yaml_path = "yaml/gt66.yaml"
    # out_path = "H:/yang.xie/works/tobacco/exps0507/exp0_gt66_120"
    # label_files = get_all_files("D:/yang.xie/works/tobacco/exps1213/gt66/Detection_0/label")
    # bg_files, _a, _b = load_dataset(yaml_path)
    # crop_data(bg_files, crop_height = crop_height, overlap = overlap, out_path = out_path, obj_files = [], ok_files = [], label_files = label_files, visual_big=False, num_workers=8)
    # generate_project(out_path, epoch = epoch, batch_size = 8, image_height = crop_height, model_version = model_version)

    # yaml_path = "yaml/guojian.yaml"
    # out_path = "H:/yang.xie/works/tobacco/exps0507/01_guojian_120"
    # bg_files, _a, _b = load_dataset(yaml_path)
    # crop_data(bg_files, crop_height = crop_height, overlap = overlap, out_path = out_path, obj_files = [], ok_files = [], label_files = [], visual_big=False, num_workers=8)
    # generate_project(out_path, epoch = epoch, batch_size = 8, image_height = crop_height, model_version = model_version)

    # yaml_path = "yaml/zazhi.yaml"
    # out_path = "H:/yang.xie/works/tobacco/exps0507/02_zazhi_120"
    # bg_files, _a, _b = load_dataset(yaml_path)
    # crop_data(bg_files, crop_height = crop_height, overlap = overlap, out_path = out_path, obj_files = [], ok_files = [], label_files = [], visual_big=False, num_workers=8)
    # generate_project(out_path, epoch = epoch, batch_size = 8, image_height = crop_height, model_version = model_version)


    # 裁剪图像
    # 功能1：将粘贴杂质粘贴到无杂质的OK背景，然后裁剪，生成标签
    # 功能2：如果不提供杂质数据，则直接对OK背景进行裁剪，生成标签
    # 功能3：如果提供的背景有标签，则会保留标签中的ng，并将ng纳入裁剪密度的统计，保证杂质粘贴不与原ng重合
    # 功能4：如果提供ok_files，即提供过检烟草数据集，则会在粘贴杂质前，将烟草先粘贴到背景
    # 拷贝n份真实数据添加到训练集
    # 生成aidi可训练的工程
    # yaml_path = "yaml/test.yaml"
    # out_path = "D:/yang.xie/works/tobacco/exps0123/example"
    # append_to_file(log_file, 'example： \n' + out_path)
    # bg_files, obj_files, ok_files = load_dataset(yaml_path)
    # label_path = "D:/yang.xie/works/tobacco/宝山数据/背景-生成测试/label"
    # label_files = get_all_files(label_path)
    # crop_data(bg_files, crop_height = 60, overlap = 30, out_path = out_path, obj_files = obj_files, ok_files = ok_files, label_files = label_files, visual_big=True, num_workers=2)
    # copy_images_with_index(real_dir, out_path, n = 2)
    # generate_project(out_path, epoch = 10, batch_size = 8)

    # 生成gt66测试工程
    # yaml_path = "yaml/gt66.yaml"
    # out_path = "H:/yang.xie/works/tobacco/exps0507/exp0_gt66"
    # label_files = get_all_files("D:/yang.xie/works/tobacco/exps1213/gt66/Detection_0/label")
    # # label_files = []
    # bg_files, _a, _b = load_dataset(yaml_path)
    # crop_data(bg_files, crop_height = 60, overlap = 30, out_path = out_path, obj_files = [], ok_files = [], label_files = label_files, visual_big=False, num_workers=8)
    # generate_project(out_path, epoch = 10, batch_size = 8)

    # yaml_path = "yaml/test1.yaml"
    # out_path = "H:/yang.xie/works/tobacco/exps0507/过检图"
    # label_files = []
    # bg_files, _a, _b = load_dataset(yaml_path)
    # crop_data(bg_files, crop_height = 60, overlap = 30, out_path = out_path, obj_files = [], ok_files = [], label_files = label_files, visual_big=False, num_workers=8)
    # generate_project(out_path, epoch = 10, batch_size = 8)

    # yaml_path = "yaml/test2.yaml"
    # out_path = "H:/yang.xie/works/tobacco/exps0507/玉溪杂质"
    # label_files = []
    # bg_files, _a, _b = load_dataset(yaml_path)
    # crop_data(bg_files, crop_height = 60, overlap = 30, out_path = out_path, obj_files = [], ok_files = [], label_files = label_files, visual_big=False, num_workers=8)
    # generate_project(out_path, epoch = 10, batch_size = 8)

    # 生成train_ok_bg测试工程
    # yaml_path = "yaml/train_ok_bg.yaml"
    # out_path = "D:/yang.xie/works/tobacco/exps0123/exp0_train_v0"
    # bg_files, _a, _b = load_dataset(yaml_path)
    # crop_data(bg_files, crop_height = 60, overlap = 30, out_path = out_path, obj_files = [], ok_files = [], label_files = [], visual_big=False, num_workers=2)
    # generate_project(out_path, epoch = 10, batch_size = 8)

    # 生成背景+OK杂质的新背景
    # yaml_path = "yaml/bg_ok.yaml"
    # out_path = r"D:\yang.xie\works\tobacco\exps1213\gt66_crop_v3"
    # bg_files, obj_files, ok_files = load_dataset(yaml_path)
    # crop_data(bg_files, crop_height = 60, overlap = 30, out_path = out_path, obj_files = obj_files, ok_files = [], label_files = [], visual_big=True, num_workers=2)

    # 生成baseline训练集
    # label_files = []
    # yaml_path = "yaml/baseline.yaml"
    # bg_files, obj_files, ok_files = load_dataset(yaml_path)
    # crop_data(bg_files, crop_height = 60, overlap = 30, out_path = out_path, obj_files = obj_files, ok_files = [], label_files = label_files, visual_big=False, num_workers=4)
    # copy_images_with_index(real_dir, out_path, n = 3)
    # generate_project(out_path, epoch = 15, batch_size = 8)
    # append_to_file(log_file, '生成基线数据集： \n' + out_path)

    # *********************************************************
    # *********************************************************

    # label_path = r"F:\yang.xie\works\tobacco\data\SD\20250318\20\label"
    # gen_simple("yaml/exps0221-exp49.yaml", "exp49", "33重复", 5, 10, label_path)

    # label_path = r"F:\yang.xie\works\tobacco\data\SD\20250318\20\label"
    # gen_simple("yaml/exps0221-exp50.yaml", "exp50", "对照40", 5, 10, label_path, 4)

    # label_path = r"F:\yang.xie\works\tobacco\data\SD\20250318\20\label"
    # gen_simple("yaml/exps0221-exp50.yaml", "exp51", "对照40", 5, 10, label_path, 4)

    # gen_simple("yaml/exps0221-exp53.yaml", "exp53", "53", 5, 10)
    # gen_simple("yaml/exps0221-exp54.yaml", "exp54", "54", 5, 10)

    # gen_simple("yaml/exps0221-exp54.yaml", "exp55", "55 copy 10", 10, 10)
    # eval_simple("exp55", "v1")

    # eval_simple("gt74_exp33", "v1", test_path = "F:/yang.xie/works/tobacco/exps0221/exp0_gt74")
    # eval_simple("exp37", "v2")
    # eval_simple("exp38", "v2")
    # eval_simple("exp39", "v2")
    # eval_simple("exp43", "v2")

    # label_path = r"F:\yang.xie\works\tobacco\data\SD\20250320\20\label"
    # gen_simple("yaml/exps0221-exp56.yaml", "exp58", "对照43", 5, 10, label_path)

    # label_path = r"F:\yang.xie\works\tobacco\data\SD\20250318\20\label"
    # gen_simple("yaml/exps0411-exp1.yaml", "exp1", "玉溪杂质库，背景", 3, 10)
    # eval_simple("exps0411_exp1", "v1")

    # gen_simple("yaml/test.yaml", "small_test", "玉溪杂质库，背景", 1, 10)

    # eval_simple("exps0221_exp37", "v3")

    # eval_simple("zuiyou", "v1")

    # eval_simple("exp58", "v1")
    # eval_simple("exp58", "v2")
    # eval_simple("exp37", "v1", test_path = "G:/yang.xie/works/tobacco/exps0507/bg480-gen")
    # eval_simple("exp33", "v3", test_path = "G:/yang.xie/works/tobacco/exps0507/bg480-gen")

    # eval_simple("exp33", "v2", test_path = "F:/yang.xie/works/tobacco/exps0411/bg1600")
    # eval_simple("exp40", "v2", test_path = "F:/yang.xie/works/tobacco/exps0411/bg1600")
    # eval_simple("exp15", "v1", test_path = "F:/yang.xie/works/tobacco/exps0411/bg90")
    # eval_simple("exp15", "v1", test_path = "F:/yang.xie/works/tobacco/exps0411/bg140")
    # eval_simple("exp15", "v1", test_path = "F:/yang.xie/works/tobacco/exps0411/ng70")
