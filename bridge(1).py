# -*- coding: utf-8 -*-
"""
识别目标，仅保存：每图在“按类筛选后”仍满足阈值（有效目标数 ≥ MIN_OBJS_PER_IMG 且 有效类别数 ≥ MIN_TYPES_PER_IMG）的结果；
要求：
- SOURCE_FOLDER 下存在多个“一级子文件夹”；
- 对每个【一级子文件夹】单独统计：
    * 入选图片张数 ≥ MIN_IMAGES_PER_SUBDIR（默认 1000）；
    * 每个类别的标注数量尽量 ≥ MIN_PER_CLASS_ANNOTS（默认 1000，若数据不足则可能达不到）；
- 每个子文件夹内图片处理顺序为“随机顺序”。

稳健性：
- 每张图独立 try/except；
- GPU 失败 → 单张 CPU 回退再试；
- 仍失败 → 记入 badlist.txt 并跳过；
- 捕错后不强制 cuda.synchronize()，仅尽量 empty_cache()。

命名规则：
- 输出文件统一加上“一级子文件夹名_”前缀，例如 QC_226_passed_xxx.jpg。
  若图片直接位于 SOURCE_FOLDER 根目录，则不加前缀（或按需在代码中自定义）。
输出结构：
<OUT_ROOT>/
  ├─ vis/                 # 入选图片（已绘框与置信度）
  ├─ images/              # 入选图片的“原图复制”，与 vis 同名（便于一一对应）
  ├─ labels/              # YOLO 标签（class cx cy w h），无 conf —— 可直接导入 VisioFirm
  ├─ labels_conf/         # YOLO 标签（class cx cy w h conf），用于审计/复核
  ├─ classes.txt          # 类别顺序（与 TARGET_NAMES 一致）
  ├─ report.csv           # 可选统计（全局）
  └─ badlist.txt          # 无法成功处理的“毒图”清单
"""

import os
# 如需更精准的错误定位，可临时打开（会变慢）：os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from ultralytics import YOLO
from pathlib import Path
import csv, time, hashlib, random
from typing import List, Set, Dict, Optional, Tuple
from collections import defaultdict
import torch
import cv2
import numpy as np
cv2.setNumThreads(0)

# --------- 稳定性设置 ---------
torch.backends.cudnn.benchmark = False
# 不强制要求完全可复现，避免 CuBLAS + deterministic 报错
try:
    torch.use_deterministic_algorithms(False)
except Exception:
    pass
try:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

# ================== 可调参数 ==================
IMG_EXTS: Set[str] = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

DEVICE            = "cuda:0"      # 或 "cpu"
STRICT_GPU        = True          # 若 GPU 校验失败且为 True，则直接退出
HALF              = False         # 先 False 更稳；稳定后可改 True
IMG_SIZE          = 1536
INFER_CONF        = 0.20          # 模型推理最小 conf
SAVE_CONF_MIN     = 0.60          # 计入“有效目标”的最小 conf（建议 >= INFER_CONF）
IOU               = 0.4
MAX_DET           = 300

# 目标类（需与模型 names 对应）。注意：以此顺序写 classes.txt 与 labels/labels_conf 中的 new_id
TARGET_NAMES      = ["bridge"]

# 每图保存阈值（保存与否依据“筛选后”的结果）
MIN_OBJS_PER_IMG  = 1
MIN_TYPES_PER_IMG = 1

# ✅ 每个“子文件夹内”，期望每类标注总量下限（尽量达到，若数据本身不足则会有提示）
MIN_PER_CLASS_ANNOTS = 5000

# ✅ 每个“一级子文件夹”中，要求至少保存多少张入选图片
MIN_IMAGES_PER_SUBDIR = 5000

# 遍历设置（这里仍用于“总枚举”，然后再按一级子文件夹分组）
RECURSIVE         = True
ONLY_SUBDIRS      = False   # 若 True：仅处理子文件夹中的图片，排除 SOURCE_FOLDER 根目录直放的图片
OUTPUT_REPORT     = True

# 路径（按需修改）
MODEL_PATH        = r"D:\code\model\best_bridge.pt"
SOURCE_FOLDER     = r"e:\Result\Good_Bad\pass\1\11"    # 遍历其下“所有层级中含图片的子文件夹”
OUT_ROOT          = r"G:\data\only_bridge_3"
# =================================================


def print_gpu_status():
    print("===== CUDA / GPU 环境检查 =====")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        num = torch.cuda.device_count()
        print(f"可见 GPU 数量: {num}")
        for i in range(num):
            props = torch.cuda.get_device_properties(i)
            total_gb = props.total_memory / (1024**3)
            print(f"  [{i}] {props.name}  {total_gb:.1f} GB  CC {props.major}.{props.minor}")
    print("================================")


def select_device(requested: str) -> str:
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            print(f"[错误] 期望使用 {requested}，但未检测到可用 CUDA。")
            return "cuda_unavailable" if STRICT_GPU else "cpu"
        try:
            idx = int(requested.split(":")[1])
        except Exception:
            idx = 0
        if idx >= torch.cuda.device_count():
            print(f"[错误] 请求的 GPU 索引超范围: {requested}")
            return "cuda_index_invalid" if STRICT_GPU else "cuda:0"
        name = torch.cuda.get_device_name(idx)
        print(f"[设备] 使用 GPU：cuda:{idx}（{name}）")
        return f"cuda:{idx}"
    else:
        print("[设备] 使用 CPU。")
        return "cpu"


def sanity_cuda_test(device: str, half: bool) -> bool:
    if not device.startswith("cuda"):
        return False
    try:
        dtype = torch.float16 if half else torch.float32
        x = torch.randn((512, 512), device=device, dtype=dtype)
        y = torch.randn((512, 512), device=device, dtype=dtype)
        _ = x @ y
        del x, y
        torch.cuda.synchronize()
        print("[校验] GPU 小矩阵乘成功 ✔")
        return True
    except Exception as e:
        print(f"[错误] GPU 运算校验失败：{e}")
        return False


def list_images_unique(folder: str, recursive: bool = True, only_subdirs: bool = False) -> List[Path]:
    """
    稳健枚举图片文件：
    - 使用 os.walk(onerror=...)，遇到损坏/无法访问的目录时直接跳过，不中断遍历；
    - only_subdirs=True 时，排除直接位于根目录的图片；
    - 去重：使用 os.path.abspath 的小写字符串作为 key。
    """
    root = Path(folder)
    files, seen = [], set()

    if not recursive:
        try:
            for name in os.listdir(root):
                p = root / name
                try:
                    if p.is_file() and p.suffix.lower() in IMG_EXTS:
                        if only_subdirs:
                            continue
                        key = os.path.abspath(str(p)).lower()
                        if key not in seen:
                            seen.add(key)
                            files.append(p)
                except Exception:
                    continue
        except Exception:
            pass
        return sorted(files)

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, onerror=lambda e: None, followlinks=False):
        for fname in filenames:
            try:
                p = Path(dirpath) / fname
                if p.suffix.lower() not in IMG_EXTS:
                    continue
                if only_subdirs:
                    try:
                        rel_parts = Path(dirpath).relative_to(root).parts
                        if len(rel_parts) <= 0:
                            continue
                    except Exception:
                        pass
                key = os.path.abspath(str(p)).lower()
                if key not in seen:
                    seen.add(key)
                    files.append(p)
            except Exception:
                continue

    return sorted(files)


def ensure_parent_dir(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def unique_flat_name(dst_dir: Path, p: Path, prefix: str = "") -> Path:
    """
    在保持“扁平+去重”的基础上，为文件名增加可选前缀（如 QC_226_passed_）。
    prefix 一般为“一级子文件夹名_”，例如 QC_226_passed_。
    """
    stem, suf = p.stem, p.suffix.lower()
    if prefix:
        stem = f"{prefix}{stem}"

    cand = dst_dir / f"{stem}{suf}"
    if not cand.exists():
        return cand

    # 将 prefix 也纳入 hash，避免不同前缀时产生冲突
    h = hashlib.md5((prefix + str(p)).encode('utf-8')).hexdigest()[:5]
    cand = dst_dir / f"{stem}__{h}{suf}"
    if not cand.exists():
        return cand

    i = 1
    while True:
        cand = dst_dir / f"{stem}__{h}__{i}{suf}"
        if not cand.exists():
            return cand
        i += 1


def draw_boxes(img, boxes_xyxy, confs, cls_names):
    h, w = img.shape[:2]
    thickness = max(1, int(round(min(h, w) / 400)))
    font_scale = max(0.4, min(1.5, thickness * 0.6))
    for (x1, y1, x2, y2), c, n in zip(boxes_xyxy, confs, cls_names):
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        label = f"{n} {c:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        y_top = max(0, y1 - th - 4)
        cv2.rectangle(img, (x1, y_top), (x1 + tw + 4, y_top + th + 4), (0, 255, 0), -1)
        cv2.putText(img, label, (x1 + 2, y_top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
    return img


def resolve_ids(model_names: Dict[int, str], target_names: List[str]) -> Tuple[List[int], Dict[int, int], Dict[int, str]]:
    """返回：模型原ID列表、oldid->newid(0~K-1)、oldid->name"""
    if isinstance(model_names, dict):
        name2id = {str(v).lower(): k for k, v in model_names.items()}
        id2name = {k: str(v) for k, v in model_names.items()}
    else:
        name2id = {str(v).lower(): i for i, v in enumerate(model_names)}
        id2name = {i: str(v) for i, v in enumerate(model_names)}
    selected_old_ids, oldid_to_newid = [], {}
    for new_id, nm in enumerate(target_names):
        k = nm.lower()
        if k not in name2id:
            print(f"[错误] 模型 names 中不存在类：{nm}；可用：{list(set(model_names.values()))}")
            return [], {}, {}
        old_id = name2id[k]
        selected_old_ids.append(old_id)
        oldid_to_newid[old_id] = new_id
    return selected_old_ids, oldid_to_newid, {i: str(id2name[i]) for i in selected_old_ids}


def predict_one(model, img_path: str, device: str, half: bool, classes: List[int]):
    """单张图片推理（首选GPU，失败则CPU回退）→ 返回 Result 或抛异常"""
    try:
        rlist = model.predict(
            source=[img_path],
            device=device, imgsz=IMG_SIZE, conf=INFER_CONF, iou=IOU, max_det=MAX_DET,
            save=False, stream=False, verbose=False, augment=False,
            half=half, workers=0, batch=1, classes=classes, agnostic_nms=False
        )
        return rlist[0]
    except Exception:
        rlist = model.predict(
            source=[img_path],
            device='cpu', imgsz=IMG_SIZE, conf=INFER_CONF, iou=IOU, max_det=MAX_DET,
            save=False, stream=False, verbose=False, augment=False,
            half=False, workers=0, batch=1, classes=classes, agnostic_nms=False
        )
        return rlist[0]


def safe_imread(path_str: str):
    """
    安全读图：
    1) 优先 np.fromfile + cv2.imdecode（兼容中文路径）
    2) 失败则退回 cv2.imread
    任一环节出现 OSError/ValueError/MemoryError → 返回 None
    """
    try:
        arr = np.fromfile(path_str, dtype=np.uint8)
        if arr is not None and arr.size > 0:
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                return img
    except (OSError, ValueError, MemoryError):
        pass
    try:
        return cv2.imread(path_str)
    except Exception:
        return None


def process_results_on_image(
    pth: Path, r, oldid_to_newid, oldid_to_name,
    save_conf_min, target_names, vis_dir, labels_c,
    images_dir, labels_dir,
    min_objs, min_types,
    filename_prefix: str = ""
) -> Tuple[bool, Optional[str], int, int, float, float, Dict[str, int]]:
    """
    返回:
      ok, out_name, kept_cnt, kept_types, avg_conf_kept, avg_conf_all, per_class_add
    per_class_add 是 {classname_lower: 本图实际写入的新增数量}。
    同时写出：
      - vis/ 带框图       （<prefix><name>.<ext>）
      - images/ 原图复制   （与 vis 同名）
      - labels_conf/      （class cx cy w h conf）
      - labels/           （class cx cy w h）
    """
    kept_xywhn, kept_xyxy, kept_conf, kept_names, all_conf = [], [], [], [], []

    cand_items = []
    if getattr(r, "boxes", None) is not None and len(r.boxes) > 0:
        xyxy   = r.boxes.xyxy.detach().cpu().numpy()
        xywhn  = r.boxes.xywhn.detach().cpu().numpy()
        confs  = r.boxes.conf.detach().cpu().numpy() if getattr(r.boxes, "conf", None) is not None else None
        clses  = r.boxes.cls.detach().cpu().numpy() if getattr(r.boxes, "cls", None) is not None else None
        if confs is None: confs = [1.0] * len(xyxy)
        if clses is None: clses = [-1]  * len(xyxy)

        for (b_xyxy, b_xywhn, c, old_id) in zip(xyxy, xywhn, confs, clses):
            c = float(c); old_id = int(old_id)
            all_conf.append(c)
            if c >= save_conf_min and old_id in oldid_to_newid:
                nm = oldid_to_name.get(old_id, "obj")
                cand_items.append((b_xyxy.tolist(), b_xywhn.tolist(), c, nm))

    # 不再做“每类上限”截断，只统计本图内的新增数量
    per_class_add = {nm.lower(): 0 for nm in target_names}
    for b_xyxy, b_xywhn, c, nm in cand_items:
        kept_xyxy.append(b_xyxy)
        kept_xywhn.append(b_xywhn)
        kept_conf.append(c)
        kept_names.append(nm)
        per_class_add[nm.lower()] += 1

    kept_cnt = len(kept_conf)
    kept_types = len(set([n.lower() for n in kept_names]))

    if kept_cnt >= min_objs and kept_types >= min_types and kept_cnt > 0:
        img = safe_imread(str(pth))
        if img is None:
            print(f"[警告] 无法读取图像（已跳过）：{pth}")
            return False, None, kept_cnt, kept_types, 0.0, (sum(all_conf)/len(all_conf) if all_conf else 0.0), {}

        # vis：绘框并保存
        img_draw = draw_boxes(img.copy(), kept_xyxy, kept_conf, kept_names)
        out_vis = unique_flat_name(vis_dir, pth, filename_prefix)  # 决定统一文件名（带前缀）
        ensure_parent_dir(out_vis)
        ext = out_vis.suffix.lower()
        encode_ext = '.jpg' if ext not in ['.jpg', '.jpeg', '.png'] else ext
        try:
            success, buf = cv2.imencode(encode_ext, img_draw)
        except Exception:
            success, buf = False, None
        if success and buf is not None:
            try:
                buf.tofile(str(out_vis))
            except Exception:
                cv2.imwrite(str(out_vis), img_draw)
        else:
            cv2.imwrite(str(out_vis), img_draw)

        # images：保存“原图复制”（与 vis 同名）
        out_img = images_dir / out_vis.name
        try:
            success2, buf2 = cv2.imencode(encode_ext, img)
        except Exception:
            success2, buf2 = False, None
        if success2 and buf2 is not None:
            try:
                buf2.tofile(str(out_img))
            except Exception:
                cv2.imwrite(str(out_img), img)
        else:
            cv2.imwrite(str(out_img), img)

        # labels_conf / labels
        target_l = [n.lower() for n in target_names]
        out_txt_conf = (labels_c / out_vis.name).with_suffix(".txt")
        out_txt      = (labels_dir / out_vis.name).with_suffix(".txt")
        ensure_parent_dir(out_txt_conf); ensure_parent_dir(out_txt)
        with out_txt_conf.open("w", encoding="utf-8") as f2, out_txt.open("w", encoding="utf-8") as f1:
            for (cx, cy, w, h), n, c in zip(kept_xywhn, kept_names, kept_conf):
                n_l = n.lower()
                new_id = target_l.index(n_l) if n_l in target_l else 0
                f2.write(f"{new_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {c:.6f}\n")
                f1.write(f"{new_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

        avg_kept = sum(kept_conf)/len(kept_conf) if kept_conf else 0.0
        avg_all  = sum(all_conf)/len(all_conf) if all_conf else 0.0
        per_class_add = {k: v for k, v in per_class_add.items() if v > 0}
        return True, out_vis.name, kept_cnt, kept_types, avg_kept, avg_all, per_class_add
    else:
        return False, None, kept_cnt, kept_types, 0.0, (sum(all_conf)/len(all_conf) if all_conf else 0.0), {}


def main():
    t0 = time.time()

    model_path = Path(MODEL_PATH)
    source_folder = Path(SOURCE_FOLDER)
    out_root = Path(OUT_ROOT)
    if not model_path.exists():
        print(f"[错误] 模型不存在: {model_path}"); return
    if not source_folder.exists():
        print(f"[错误] 源文件夹不存在: {source_folder}"); return
    out_root.mkdir(parents=True, exist_ok=True)

    vis_dir   = out_root / "vis"
    images_d  = out_root / "images"
    labels_c  = out_root / "labels_conf"
    labels_d  = out_root / "labels"
    for d in [vis_dir, images_d, labels_c, labels_d]:
        d.mkdir(parents=True, exist_ok=True)

    (out_root / "classes.txt").write_text("\n".join(TARGET_NAMES) + "\n", encoding="utf-8")

    # 设备
    print_gpu_status()
    device = select_device(DEVICE)
    if device in ("cuda_unavailable", "cuda_index_invalid"):
        print("[退出] 未能按要求启用 GPU。"); return
    half_arg = bool(HALF and device.startswith("cuda"))
    if device.startswith("cuda") and not sanity_cuda_test(device, half_arg):
        if half_arg:
            # 如果 FP16 校验失败，退回 FP32 再试一次
            half_arg = False
            if not sanity_cuda_test(device, half_arg):
                if STRICT_GPU:
                    print("[退出] GPU 校验失败（严格模式）。"); return
                device = "cpu"
        else:
            if STRICT_GPU:
                print("[退出] GPU 校验失败（严格模式）。"); return
            device = "cpu"

    # 模型
    try:
        model = YOLO(str(model_path))
        try:
            model.to(device)
        except Exception as e:
            print(f"[警告] model.to({device}) 失败：{e}")
            if device.startswith("cuda") and STRICT_GPU:
                print("[退出] 严格模式下无法继续。"); return
            device = "cpu"; half_arg = False
    except Exception as e:
        print(f"[错误] 模型加载失败：{e}"); return

    # 解析类映射
    names: Dict[int, str] = model.names or {}
    selected_old_ids, oldid_to_newid, oldid_to_name = resolve_ids(names, TARGET_NAMES)
    if not selected_old_ids:
        return
    print(f"[仅检测] {[(i, names[i]) for i in selected_old_ids]}")
    print(f"[映射] 模型旧ID→新ID：{oldid_to_newid}")

    # ========= 全局枚举一次图片，然后按“一级子文件夹”分组 =========
    imgs_all_flat = list_images_unique(str(source_folder), recursive=RECURSIVE, only_subdirs=ONLY_SUBDIRS)
    if not imgs_all_flat:
        print("在指定文件夹中未找到图像文件"); return
    total_images = len(imgs_all_flat)
    print(f"总共找到 {total_images} 张待处理图像（含所有子文件夹）")

    # 按 source_folder 下的“一级子文件夹名”分组
    # 例如：G:\\pass\\QC_226_passed\\xxx.jpg → 子文件夹 QC_226_passed
    # 若图片直接在根目录 G:\\pass\\ 下，则 key 为 "__root__"
    images_by_subdir: Dict[str, List[Path]] = defaultdict(list)
    for pth in imgs_all_flat:
        try:
            rel = pth.relative_to(source_folder)
        except ValueError:
            images_by_subdir["__root__"].append(pth)
            continue
        parts = rel.parts
        if len(parts) == 1:
            key = "__root__"
        else:
            key = parts[0]
        images_by_subdir[key].append(pth)

    # 预热（用任意一张图）
    try:
        _ = predict_one(model, str(imgs_all_flat[0]), device, half_arg, selected_old_ids)
        if device.startswith("cuda"):
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        print("[预热] 成功。")
    except Exception as e:
        print(f"[警告] 预热失败：{repr(e)}，继续按逐图处理…")

    # 报表与坏图
    report_csv = out_root / "report.csv"
    badlist_txt = out_root / "badlist.txt"
    fcsv = open(report_csv, "w", newline="", encoding="utf-8") if OUTPUT_REPORT else None
    writer = None
    if fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["image_name", "kept_objs", "kept_types", "avg_conf_kept", "avg_conf_all"])

    # 全局统计
    total_saved_images = 0
    total_processed_images = 0
    global_ann_counter = {nm.lower(): 0 for nm in TARGET_NAMES}
    subdir_saved_counts: Dict[str, int] = {}
    subdir_class_counts: Dict[str, Dict[str, int]] = {}

    # ========= 按“子文件夹”循环处理 =========
    for sub_name, img_list in images_by_subdir.items():
        if not img_list:
            continue

        print(f"\n=== 处理子文件夹: {sub_name} （{len(img_list)} 张图）===")

        # 根据一级子文件夹名设置前缀：
        #   pass\\QC_226_passed\\xxx.jpg → 前缀 "QC_226_passed_"
        #   直接位于 SOURCE_FOLDER 根目录的图，前缀留空
        if sub_name == "__root__":
            filename_prefix = ""
        else:
            filename_prefix = f"{sub_name}_"

        # 每个子文件夹内顺序随机
        random.shuffle(img_list)

        # 该子文件夹内的“每类标注计数器”
        ann_counter_sub = {nm.lower(): 0 for nm in TARGET_NAMES}
        saved_images_sub = 0
        processed_sub = 0
        num_images_sub = len(img_list)

        for pth in img_list:
            # 若已经满足：图片张数 + 每类标注数量，都达到要求，则提前结束该子文件夹
            if saved_images_sub >= MIN_IMAGES_PER_SUBDIR and all(
                ann_counter_sub[nm.lower()] >= MIN_PER_CLASS_ANNOTS for nm in TARGET_NAMES
            ):
                print(f"\n[子文件夹 {sub_name}] 已达到最小保存张数 {MIN_IMAGES_PER_SUBDIR} 且每类标注数 ≥ {MIN_PER_CLASS_ANNOTS}，提前结束该子文件夹。")
                break

            pstr = str(pth)
            try:
                r = predict_one(model, pstr, device, half_arg, selected_old_ids)
            except Exception:
                with badlist_txt.open("a", encoding="utf-8") as fb:
                    fb.write(pstr + "\n")
                processed_sub += 1
                total_processed_images += 1
                if device.startswith("cuda"):
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                print(f"\r[{sub_name}] 进度: {processed_sub}/{num_images_sub} | 已保存(子): {saved_images_sub} | 坏图+1", end="", flush=True)
                continue

            ok, out_name, kept_cnt, kept_types, avg_kept, avg_all, per_add = process_results_on_image(
                Path(pth), r, oldid_to_newid, oldid_to_name,
                SAVE_CONF_MIN, TARGET_NAMES, vis_dir, labels_c,
                images_d, labels_d,
                MIN_OBJS_PER_IMG, MIN_TYPES_PER_IMG,
                filename_prefix=filename_prefix,
            )

            if ok:
                # 更新该子文件夹内的计数 & 全局计数
                for k, v in per_add.items():
                    ann_counter_sub[k] += v
                    global_ann_counter[k] += v
                saved_images_sub += 1
                total_saved_images += 1
                if writer:
                    writer.writerow([out_name, kept_cnt, kept_types, f"{avg_kept:.4f}", f"{avg_all:.4f}"])

            processed_sub += 1
            total_processed_images += 1

            if device.startswith("cuda"):
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

            brief_quota_sub = " | ".join(
                [f"{nm}:{ann_counter_sub[nm.lower()]}" for nm in TARGET_NAMES]
            )
            print(f"\r[{sub_name}] 进度: {processed_sub}/{num_images_sub} | 已保存(子): {saved_images_sub} | {brief_quota_sub}", end="", flush=True)

        subdir_saved_counts[sub_name] = saved_images_sub
        subdir_class_counts[sub_name] = ann_counter_sub.copy()

        if saved_images_sub < MIN_IMAGES_PER_SUBDIR:
            print(f"\n[提示] 子文件夹 {sub_name} 最终仅保存 {saved_images_sub} 张，未达到期望的 {MIN_IMAGES_PER_SUBDIR} 张。")

        for nm in TARGET_NAMES:
            cnt_cls = ann_counter_sub[nm.lower()]
            if cnt_cls < MIN_PER_CLASS_ANNOTS:
                print(f"[提示] 子文件夹 {sub_name} 中类别 {nm} 仅 {cnt_cls} 条标注，未达到期望的 {MIN_PER_CLASS_ANNOTS} 条。")

    if fcsv:
        fcsv.close()

    dt = time.time() - t0
    print("\n===== 汇总 =====")
    print(f"输出根目录: {out_root}")
    print(f"vis/: {len(list((out_root/'vis').glob('*')))}")
    print(f"images/: {len(list((out_root/'images').glob('*')))}")
    print(f"labels/: {len(list((out_root/'labels').glob('*.txt')))}")
    print(f"labels_conf/: {len(list((out_root/'labels_conf').glob('*.txt')))}")
    if OUTPUT_REPORT:
        print(f"report.csv: {report_csv}")
    print(f"坏图清单（若存在）：{badlist_txt if badlist_txt.exists() else '无'}")

    print("\n各子文件夹已保存图像张数（目标 MIN_IMAGES_PER_SUBDIR）:")
    for sub_name, cnt in subdir_saved_counts.items():
        print(f"  {sub_name}: {cnt} 张")

    print("\n各子文件夹内每类标注数量（目标 MIN_PER_CLASS_ANNOTS）:")
    for sub_name, cls_dict in subdir_class_counts.items():
        print(f"  子文件夹: {sub_name}")
        for nm in TARGET_NAMES:
            print(f"    {nm}: {cls_dict[nm.lower()]}")

    print("\n每类已写入标注数量（所有子文件夹合计）:")
    for nm in TARGET_NAMES:
        print(f"  {nm}: {global_ann_counter[nm.lower()]}")

    print(f"\n总处理图片数: {total_processed_images}")
    print(f"总入选图片数: {total_saved_images}")
    print(f"总耗时: {dt:.2f} 秒")


if __name__ == "__main__":
    try:
        main()
    finally:
        import gc
        try:
            del model
        except Exception:
            pass
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        gc.collect()
