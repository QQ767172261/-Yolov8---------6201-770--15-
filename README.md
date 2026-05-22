![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/eb89761a683744cfb2a07eda866902f3.png)
害虫检测 害虫检测 目标检测数据集。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/410484a5dbbc4f8a90a1eb5d023b59c0.png)

高质量数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b0c3c29996594fd2805e6e16f3434438.png)

数据集已经划分为训练集和验证集,其中训练集6201张图片,验证集770张图片。已经标注好 txt格式，
包含类别标签yaml文件可直接用于模型训练。数据集亲测有效，yolov8n实测平均map0.5为91.8%，分为15类昆虫和害虫（见图）。数据集为标准的yolo格式
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/87492e2cf5cf4247bb5262f54a40f29a.png)
YOLOv8 害虫检测

```bash
import os
import glob
import yaml
from pathlib import Path
import torch
from IPython.display import Image, clear_output
from ultralytics import YOLO

# 设置随机种子以保证可重复性
torch.manual_seed(42)

# 定义数据集路径
dataset_dir = 'path/to/dataset'

# 加载现有的 YAML 配置文件
yaml_file_path = os.path.join(dataset_dir, 'data.yaml')
with open(yaml_file_path, 'r') as f:
    data_config = yaml.safe_load(f)

# 打印数据配置信息
print("Data Configuration:")
print(data_config)

# 训练模型
model = YOLO('yolov8n.pt')  # 加载预训练的YOLOv8n模型

results = model.train(
    data=yaml_file_path,
    epochs=100,
    imgsz=640,
    batch=16,
    name='pest_detection',
    project='runs/train'
)

# 评估模型
metrics = model.val()

# 可视化预测结果
source_image = '../path/to/dataset/val/sample.jpg'  # 替换为你要测试的图片路径
results = model.predict(source=source_image, conf=0.25, iou=0.45, save=True, save_txt=True)

# 显示预测结果
Image(filename='runs/detect/predict/sample.jpg')




```
好的，了解了你的需求。你有一个害虫检测目标检测数据集，已经划分为训练集和验证集，并且标注格式为YOLO的TXT文件。数据集包含15类昆虫和害虫，并且附带了一个可以直接用于模型训练的YAML配置文件。你提到使用YOLOv8n实测平均mAP@0.5达到了91.8%。

### 项目介绍

#### 数据准备
- **数据集**: 包含6,201张训练图像和770张验证图像。
- **标注格式**: YOLO TXT格式。
- **类别**:
  - 共15类昆虫和害虫（具体类别名称见图）。
- **配置文件**: 提供了一个可以直接使用的YAML文件。

#### 模型选择
- **YOLOv8**: 使用YOLOv8进行目标检测。YOLOv8是YOLO系列的最新版本，具有更高的性能和更好的精度。

#### 功能
- **数据加载**: 自动从指定目录加载图像和标注文件。
- **模型训练**: 使用YOLOv8进行训练。
- **模型评估**: 在验证集上评估模型性能。
- **结果保存**: 保存训练日志和最佳模型权重。
- **可视化预测结果**: 可视化预测结果以进行验证。

### 代码实现

首先，确保你已经安装了YOLOv8库和其他必要的依赖项。你可以通过以下命令安装YOLOv8：

```bash
pip install ultralytics
```

接下来，我们编写代码来组织数据集并训练YOLOv8模型。假设数据集已经是标准的YOLO格式，并且按照给定的比例划分好了训练集和验证集。



### 如何使用这些代码

1. **准备数据**：
   - 确保你的数据集格式正确，包含训练集、验证集文件夹，以及对应的标注文件。
   - 示例数据结构如下：
     ```
     path/to/dataset/
     ├── train/
     │   ├── images/
     │   │   ├── image1.jpg
     │   │   ├── image2.jpg
     │   │   └── ...
     │   ├── labels/
     │   │   ├── image1.txt
     │   │   ├── image2.txt
     │   │   └── ...
     ├── val/
     │   ├── images/
     │   │   ├── image1.jpg
     │   │   ├── image2.jpg
     │   │   └── ...
     │   ├── labels/
     │   │   ├── image1.txt
     │   │   ├── image2.txt
     │   │   └── ...
     ├── data.yaml
     ```

2. **替换数据路径**：
   - 在代码中，将 `'path/to/dataset'` 替换为你的数据集路径。
   ```python
   dataset_dir = 'your_dataset_directory'
   ```

3. **运行代码**：
   - 将上述代码复制到你的Python脚本中，并运行该脚本。
   - 确保你已经安装了所需的库：
     ```bash
     pip install ultralytics
     ```

### 示例：使用自定义数据集

假设你有一个新的数据集 `my_pest_detection_dataset`，其内容如下：

```
my_pest_detection_dataset/
├── train/
│   ├── images/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── labels/
│   │   ├── image1.txt
│   │   ├── image2.txt
│   │   └── ...
├── val/
│   ├── images/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── labels/
│   │   ├── image1.txt
│   │   ├── image2.txt
│   │   └── ...
├── data.yaml
```

你可以按照以下步骤进行替换：

1. **修改数据路径**：
   ```python
   dataset_dir = 'my_pest_detection_dataset'
   ```

2. **运行完整的代码**：
   - 将所有代码整合到一个Python脚本中，并运行该脚本。

### 注释说明

代码中包含了详细的注释，帮助你理解每个部分的功能。以下是关键部分的注释：

- **数据准备**：
  - `data_config`: 加载现有的YAML配置文件，该文件已经包含了训练集、验证集的路径和类别信息。
  
- **模型训练**：
  - `model.train`: 使用YOLOv8进行训练。
  
- **模型评估**：
  - `model.val`: 在验证集上评估模型性能。
  
- **可视化预测结果**：
  - `model.predict`: 进行推理并显示预测结果。

### 结果

运行代码后，你将得到以下结果：

1. **控制台输出**：
   - 训练过程中每个epoch的日志信息。
   - 验证集上的评价指标（如mAP）。
   
2. **文件输出**：
   - `runs/train/pest_detection/weights/best.pt`: 最佳模型权重。
   - `runs/val/exp/results.txt`: 验证结果。
   
3. **图像输出**：
   - `runs/detect/predict/sample.jpg`: 带有预测边界的图像。

希望这些详细的信息和代码能够帮助你顺利实施和优化你的项目。如果你有任何进一步的问题或需要更多帮助，请随时提问！

### 运行步骤总结

1. **安装YOLOv8**：
   ```bash
   pip install ultralytics
   ```

2. **准备数据集**：
   - 确保数据集路径正确，并且包含训练集、验证集文件夹，以及对应的标注文件。

3. **运行训练脚本**：
   ```bash
   python your_script_name.py
   ```

4. **评估模型**：
   - 评估结果会在训练结束后自动输出在控制台和文件中。

5. **可视化预测结果**：
   - 测试图像的结果会保存在 `runs/detect/predict/` 文件夹中，可以直接查看带有预测边界的图像。

希望这些详细的指导和代码示例能帮助你成功实现和优化你的害虫检测项目。
