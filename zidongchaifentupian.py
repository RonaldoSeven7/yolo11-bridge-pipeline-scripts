import os
import shutil

# -------------------------- 配置路径（根据你的实际路径修改） --------------------------
# 训练集/验证集图片所在目录
TRAIN_IMG_DIR = r"D:\bridge_dataset\train\images"
VAL_IMG_DIR = r"D:\bridge_dataset\val\images"

# 训练集/验证集标签目标目录（要复制到的地方）
TRAIN_LABEL_DIR = r"D:\bridge_dataset\train\labels"
VAL_LABEL_DIR = r"D:\bridge_dataset\val\labels"

# 原始标签根目录（VisioFirm导出的标签所在位置）
ORIGINAL_LABEL_ROOT = r"D:\Moshishibie\xvnlianmoxing\VisioFirm_YOLO\train\labels"
# -------------------------------------------------------------------------------------

# 创建标签目录（如果不存在）
os.makedirs(TRAIN_LABEL_DIR, exist_ok=True)
os.makedirs(VAL_LABEL_DIR, exist_ok=True)


# 定义复制标签的函数
def copy_matching_labels(img_dir, target_label_dir, original_label_dir):
    # 获取图片文件名（不含后缀）
    img_files = [f for f in os.listdir(img_dir) if not f.startswith('.')]
    img_names = [os.path.splitext(f)[0] for f in img_files]

    copied_count = 0
    missing_count = 0

    for img_name in img_names:
        # 原始标签路径
        original_label_path = os.path.join(original_label_dir, f"{img_name}.txt")
        # 目标标签路径
        target_label_path = os.path.join(target_label_dir, f"{img_name}.txt")

        if os.path.exists(original_label_path):
            # 复制标签文件
            shutil.copy(original_label_path, target_label_path)
            copied_count += 1
        else:
            print(f"⚠️  未找到标签：{original_label_path}")
            missing_count += 1

    return copied_count, missing_count


# 处理训练集标签
print("===== 处理训练集标签 =====")
train_copied, train_missing = copy_matching_labels(TRAIN_IMG_DIR, TRAIN_LABEL_DIR, ORIGINAL_LABEL_ROOT)
print(f"✅ 训练集：成功复制 {train_copied} 个标签，缺失 {train_missing} 个标签\n")

# 处理验证集标签
print("===== 处理验证集标签 =====")
val_copied, val_missing = copy_matching_labels(VAL_IMG_DIR, VAL_LABEL_DIR, ORIGINAL_LABEL_ROOT)
print(f"✅ 验证集：成功复制 {val_copied} 个标签，缺失 {val_missing} 个标签\n")

print("🎉 标签复制完成！")