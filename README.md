# ultrasound_infer

**功能**  
- 自动识别超声图像器官（示例：liver / thyroid）
- 使用 UltraSam 对图像进行分割（预留权重占位）
- 无需训练即可运行（需按说明下载权重）

**目录结构**
```
ultrasound_infer/
├── models/
│   ├── classifier.py
│   └── ultrasam_wrapper.py
├── weights/
│   ├── ultrasam_ultrasound.pth   # 请放入 UltraSam 官方权重（占位文件）
│   └── classifier_imagenet.pth   # 可选：如果你有微调权重
├── infer_pipeline.py
├── requirements.txt
└── README.md
```

**准备（必须）**
1. 将 UltraSam 的模型权重文件放到 `weights/ultrasam_ultrasound.pth`。
   - 如果你使用 UltraSam 官方 checkpoint，请下载后重命名为该文件名。
   - 本仓库不包含 UltraSam 权重（版权/体积原因）。
2. （可选）若你有分类器微调权重，请放到 `weights/classifier_imagenet.pth`。

**安装依赖**
```bash
python -m venv venv
source venv/bin/activate   # linux/mac
venv\Scripts\activate    # windows
pip install -r requirements.txt
```

**运行示例**
```bash
python infer_pipeline.py --image path/to/your_ultrasound.png
```
控制台会打印识别结果并在同目录生成 `image_mask.png`。

**说明**
- 本工程使用预训练的 ImageNet 分类骨干（EfficientNet-B0）。分类器直接用 ImageNet 权重做零样本推理，效果有限，可酌情微调。
- `models/ultrasam_wrapper.py` 中提供了一个**示例封装**，用于快速替换为你本地的 UltraSam 推理接口。当前实现按占位方式读取 `weights/ultrasam_ultrasound.pth`（如果该文件为真实 UltraSam 权重且接口吻合，则可直接运行）。
- 如需我把 UltraSam 官方推理代码（if available）适配到这个 wrapper，我可以继续帮你修改。
