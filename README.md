# YOLO11 桥梁目标检测与批处理推理脚本集

围绕 YOLO11 桥梁/目标检测搭建的训练、数据集划分与批处理推理脚本集合（623 SLOC），其中核心推理与评估脚本 `bridge(1).py` 达 **664 行**，保留完整的 50 epoch 训练曲线与指标日志。

> **English Overview**: YOLO11 training, dataset splitting, and batch-inference scripts for bridge object detection (623 SLOC), including real 50-epoch training logs and curves. Datasets, weights, and third-party repos (`ultralytics`, `VisioFirm`, `yolo_ros`) are excluded.

## 脚本清单

| 文件 | 职责说明 |
| --- | --- |
| `bridge(1).py` | 核心批处理检测/去重/计时与结果汇总脚本（664 行） |
| `train_bridge(1).py` | YOLO11 模型训练入口（44 行） |
| `zidongchaifentupian.py` | 数据集图片自动划分脚本 |
| `ceshi.py` | 辅助测试脚本 |
| `configs/VisioFirm_YOLO_data.yaml` | YOLO 数据集类别配置参考 |

## 实测训练结果（50 epochs，`runs/detect/bridge_train/results.csv` 第 50 轮）

| 指标 | 数值 |
| --- | :---: |
| Precision | `0.540` |
| Recall | `0.305` |
| mAP@0.5 | `0.345` |
| mAP@0.5:0.95 | `0.103` |

| 训练曲线 | 归一化混淆矩阵 |
| :---: | :---: |
| ![Training Results](runs/detect/bridge_train/results.png) | ![Confusion Matrix](runs/detect/bridge_train/confusion_matrix_normalized.png) |

## 环境与复现提示

```bash
pip install -r requirements.txt
```

## 已知局限与后续展望

- 脚本中仍保留原工作机硬编码路径（如 `D:\code\model\best_bridge.pt`、`D:/Moshishibie/...`、`D:\bridge_dataset\...`），运行前请按本地路径修改。
- 不含桥梁原始数据集图片与 `.pt` 权重文件。
- **后续展望**：将路径与超参改为 `argparse` CLI 参数，补充更高分辨率与数据增强对照实验以提升召回率与 mAP。
