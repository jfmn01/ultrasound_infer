import sys
import torch
import numpy as np
import cv2
from pathlib import Path

# === 1️⃣ 引入 UltraSam 源码路径 ===
ULTRASAM_PATH = Path("/data/suziren25/suziren/UltraSam-main")
if str(ULTRASAM_PATH) not in sys.path:
    sys.path.append(str(ULTRASAM_PATH))

# === 2️⃣ 导入 UltraSam 模型 ===
# 按 UltraSam 官方仓库结构导入主模型
try:
    from models.ultrasam import UltraSAM  # UltraSam-main/models/ultrasam.py
except ModuleNotFoundError:
    raise ImportError(
        f"未找到 UltraSAM 模型，请确认路径正确: {ULTRASAM_PATH}/models/ultrasam.py"
    )

# === 3️⃣ UltraSam 封装类 ===
class UltraSamWrapper:
    """
    UltraSam 模型推理封装
    - 自动加载权重 UltraSam.pth
    - 输入超声图像路径
    - 输出分割 mask（numpy 数组）
    """

    def __init__(self, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = UltraSAM().to(self.device)

        ckpt_path = ULTRASAM_PATH / "UltraSam.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"未找到模型权重: {ckpt_path}")

        print(f"🔹 正在加载 UltraSam 权重: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location=self.device)
        if "state_dict" in state_dict:  # 兼容Lightning等格式
            state_dict = state_dict["state_dict"]
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()
        print("✅ UltraSam 模型加载完成")

    def preprocess(self, image_path: str):
        """图像预处理（根据 UltraSam 预期输入大小调整）"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (512, 512))  # 统一大小，可按 UltraSam 要求调整
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        return img.to(self.device)

    def segment(self, image_path: str, save_path=None):
        """执行推理并输出 mask"""
        input_tensor = self.preprocess(image_path)
        with torch.no_grad():
            pred = self.model(input_tensor)

        # 转为二值 mask
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        mask = (torch.sigmoid(pred).squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        if save_path:
            mask_img = (mask * 255).astype(np.uint8)
            cv2.imwrite(str(save_path), mask_img)
            print(f"🩻 分割结果已保存: {save_path}")

        return mask
