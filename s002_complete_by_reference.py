import os
import shutil
import random


def complete_by_reference2(dir1, dir2, dir3, num, flag=True):
    """
    先根据 dir1 → dir2 复制原图到 dir3，再补齐每类到 num。
    如果 flag 为 True 且 dir2 可用数量不足，则随机复制已有图并重命名为 xxx_1.png、xxx_2.png 等，直到满足数量要求。
    """
    # 构建 {A.png: 类别} 映射
    name_to_class = {}
    for class_name in os.listdir(dir2):
        class_path = os.path.join(dir2, class_name)
        if not os.path.isdir(class_path):
            continue
        for fname in os.listdir(class_path):
            if fname.endswith(".png"):
                name_to_class[fname] = class_name

    # 创建输出目录
    os.makedirs(dir3, exist_ok=True)

    # 第一阶段：复制 dir1 中原图到 dir3
    existing_in_class = {}
    for fname in os.listdir(dir1):
        if not fname.endswith('.png') or '-' not in fname:
            continue
        base_name = fname.split('-')[0] + '.png'
        class_name = name_to_class.get(base_name)
        if class_name is None:
            print(f"[跳过] 未找到类别：{fname}")
            continue

        src = os.path.join(dir2, class_name, base_name)
        dst_dir = os.path.join(dir3, class_name)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, base_name)

        shutil.copy2(src, dst)
        existing_in_class.setdefault(class_name, set()).add(base_name)

    # 第二阶段：补齐数量
    for class_name in os.listdir(dir2):
        src_class_dir = os.path.join(dir2, class_name)
        dst_class_dir = os.path.join(dir3, class_name)
        os.makedirs(dst_class_dir, exist_ok=True)

        existing = existing_in_class.get(class_name, set())
        existing.update(os.listdir(dst_class_dir))
        existing = set(existing)

        total_existing = len(existing)

        all_available = [f for f in os.listdir(src_class_dir) if f.endswith('.png')]
        available_set = set(all_available)
        candidates = list(available_set - existing)

        # 首先尽可能补充未用过的
        need = num - total_existing
        if need <= 0:
            continue

        random.shuffle(candidates)
        to_copy = candidates[:need]

        for fname in to_copy:
            shutil.copy2(os.path.join(src_class_dir, fname),
                         os.path.join(dst_class_dir, fname))
            existing.add(fname)

        total_existing += len(to_copy)
        need = num - total_existing

        # 如果还不够，且 flag=True，重复已有图并重命名
        augmented = 0
        if need > 0 and flag:
            print(f"[扩充] 类别 {class_name}：图片不足，开始重复已有图 {need} 张")
            existing_files = list(existing)
            while augmented < need:
                base = random.choice(existing_files)
                base_name, ext = os.path.splitext(base)
                suffix = 1
                while True:
                    new_name = f"{base_name}_{suffix}{ext}"
                    if new_name not in existing:
                        break
                    suffix += 1
                src_path = os.path.join(dst_class_dir, base)
                dst_path = os.path.join(dst_class_dir, new_name)
                shutil.copy2(src_path, dst_path)
                existing.add(new_name)
                augmented += 1

        print(f"[完成] 类别 {class_name}：已拷贝 {len(to_copy)} 张，扩充 {augmented} 张，总数 {len(existing)} / {num}")


def complete_by_reference(dir1, dir2, dir3, num):
    """
    先根据 dir1 → dir2 复制原图到 dir3，再补齐每类到 num，若 dir2 不足，则补到最大可用数量。
    """
    # 构建 {A.png: 类别} 映射
    name_to_class = {}
    for class_name in os.listdir(dir2):
        class_path = os.path.join(dir2, class_name)
        if not os.path.isdir(class_path):
            continue
        for fname in os.listdir(class_path):
            if fname.endswith(".png"):
                name_to_class[fname] = class_name

    # 创建输出目录
    os.makedirs(dir3, exist_ok=True)

    # 第一阶段：复制 dir1 中原图到 dir3
    existing_in_class = {}
    for fname in os.listdir(dir1):
        if not fname.endswith('.png') or '-' not in fname:
            continue
        base_name = fname.split('-')[0] + '.png'
        class_name = name_to_class.get(base_name)
        if class_name is None:
            print(f"[跳过] 未找到类别：{fname}")
            continue

        src = os.path.join(dir2, class_name, base_name)
        dst_dir = os.path.join(dir3, class_name)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, base_name)

        shutil.copy2(src, dst)
        existing_in_class.setdefault(class_name, set()).add(base_name)

    # 第二阶段：补齐或限制数量
    for class_name in os.listdir(dir2):
        src_class_dir = os.path.join(dir2, class_name)
        dst_class_dir = os.path.join(dir3, class_name)
        os.makedirs(dst_class_dir, exist_ok=True)

        # 已有的图片名（含第一阶段+已有的）
        existing = existing_in_class.get(class_name, set())
        existing.update(os.listdir(dst_class_dir))
        existing = set(existing)

        total_existing = len(existing)

        # 所有可用原图（从 dir2 中取）
        all_available = [f for f in os.listdir(src_class_dir) if f.endswith('.png')]
        available_set = set(all_available)
        candidates = list(available_set - existing)

        max_possible = len(all_available)  # dir2/该类 可用总数
        target_num = min(num, max_possible)

        if total_existing >= target_num:
            continue

        need = target_num - total_existing
        random.shuffle(candidates)
        to_copy = candidates[:need]

        for fname in to_copy:
            shutil.copy2(os.path.join(src_class_dir, fname),
                         os.path.join(dst_class_dir, fname))
            existing.add(fname)

        print(f"[补齐] 类别 {class_name}：已有 {total_existing}，补充 {len(to_copy)}，总计 {len(existing)}（最多允许 {target_num}）")

# 示例用法
if __name__ == "__main__":
    dir1 = r"E:\保山杂物抠图"
    dir2 = r"E:\保山杂物抠图"
    dir3 = r"E:\样本推荐-类别平衡200"

    # 执行函数
    complete_by_reference2(dir1, dir2, dir3, 200)