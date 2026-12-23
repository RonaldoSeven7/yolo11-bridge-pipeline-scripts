import torch

torch.cuda.empty_cache()  # 清空GPU缓存，减少显存残留

from ultralytics import YOLO

# 加载最轻量的YOLO11n模型（显存占用最低）
model = YOLO("yolo11n.pt")

# 开始训练（参数适配RTX 4060 Laptop 8G显存）
results = model.train(
    # 数据集配置
    data="D:/Moshishibie/xvnlianmoxing/VisioFirm_YOLO/data.yaml",

    # 训练基础参数
    epochs=50,  # 训练轮数（新手足够）
    batch=1,  # 批次大小（最低显存占用）
    imgsz=640,  # 输入图片尺寸（32的倍数，显存友好）
    device="0",  # 使用第0块GPU（无GPU则改为"cpu"）

    # 显存优化参数
    workers=0,  # 关闭多线程加载（避免内存占用）
    mosaic=0.0,  # 关闭mosaic增强（减少临时显存占用）
    multi_scale=False,  # 关闭多尺度训练（固定尺寸）
    amp=True,  # 开启混合精度训练（省显存）

    # 训练策略参数
    lr0=0.001,  # 初始学习率
    lrf=0.01,  # 最终学习率因子
    optimizer="AdamW",  # 优化器（收敛更稳定）
    patience=30,  # 早停机制（30轮无提升自动停止）

    # 保存与日志参数
    save=True,  # 保存权重
    save_period=10,  # 每10轮保存一次
    project="runs/detect",  # 结果保存目录
    name="bridge_train",  # 训练任务名称
    plots=True  # 生成训练曲线和混淆矩阵
)

# 打印训练结果摘要
print("训练完成！")
print(f"最优模型权重路径：{results.save_dir}/weights/best.pt")
print(f"训练曲线保存路径：{results.save_dir}/results.png")