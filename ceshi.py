# 导入ultralytics库
import ultralytics

# 查看库版本（需≥8.2.0才支持YOLO11）
print("ultralytics版本：", ultralytics.__version__)

# 验证YOLO类是否可导入（YOLO11的核心入口）
from ultralytics import YOLO
print("YOLO类导入成功")
# 加载YOLO11的轻量版预训练模型（n=nanodet，s/m/l/x为更大模型）
model = YOLO("yolo11n.pt")  # 也可选yolo11s.pt、yolo11m.pt等

# 查看模型信息（验证模型结构加载成功）
print("YOLO11模型信息：")
print(model.info())  # 输出模型层数、参数量、计算量等
# 1. 准备测试图片（替换为你的图片路径，如"test.jpg"）
img_path = "test.jpg"  # 若没有测试图，可先用Ultralytics示例图："https://ultralytics.com/images/bus.jpg"

# 2. 执行推理（predict方法是YOLO11的核心推理接口）
results = model(img_path)

# 3. 验证推理结果
print("\n推理结果验证：")
# 查看检测到的目标数量
print(f"检测到目标数量：{len(results[0].boxes)}")
# 查看第一个目标的类别、置信度、坐标
if len(results[0].boxes) > 0:
    box = results[0].boxes[0]
    print(f"第一个目标：类别={results[0].names[box.cls[0].item()]}, 置信度={box.conf[0].item():.2f}, 坐标={box.xyxy[0].tolist()}")

# 4. 保存推理结果图片（可选，直观验证）
results[0].save("yolo11_result.jpg")  # 保存到当前目录，打开可查看标注后的图片
# 调用摄像头（0为默认摄像头）实时推理，按Q退出
results = model(source=0, show=True, conf=0.25)
# 检查模型是否自动使用GPU
print("\nGPU加速验证：")
print(f"模型当前设备：{model.device}")  # 输出cuda:0（GPU）或cpu

# 强制用GPU推理（若有GPU）
if model.device.type == "cuda":
    # 重新推理，验证GPU运算
    results = model(img_path, device="cuda:0")
    print("GPU推理成功！")
else:
    print("仅CPU推理（无GPU或PyTorch CUDA版未安装）")