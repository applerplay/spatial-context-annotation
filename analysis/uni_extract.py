"""
uni_extract.py — UNI2-h 特征提取 (80 的尺度检验与 78 的外部验证共用)

模型与预处理按 MahmoodLab/UNI2-h 模型卡: timm ViT-giant 变体, 输入 224×224,
Resize(224) → ToTensor → Normalize(ImageNet mean/std), 输出 1536 维 CLS 特征。
权重获取 (二选一):
  1) 已登录 HuggingFace 且有 UNI2-h 访问权限: 自动从 hf-hub:MahmoodLab/UNI2-h 下载
  2) 本地权重: 设环境变量 UNI_CKPT=/path/to/pytorch_model.bin
复现 DLPFC 的 UNI 特征时，应与原始提取设置保持一致。原始脚本见 analysis/provenance/。
"""
import os
import numpy as np

UNI_KW = None


def load_uni(device=None):
    import torch, timm
    from torchvision import transforms
    kw = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
              mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
              act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
    ck = os.environ.get("UNI_CKPT")
    if ck:
        model = timm.create_model("vit_giant_patch14_224", pretrained=False, **kw)
        sd = torch.load(ck, map_location="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[UNI] 本地权重 {ck}: missing={len(missing)} unexpected={len(unexpected)}")
    else:
        model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kw)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().to(device)
    tf = transforms.Compose([transforms.Resize(224), transforms.ToTensor(),
                             transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    return model, tf, device


def open_image(path):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    return Image.open(path).convert("RGB")


def extract(img, rows, cols, patch_px, model, tf, device, batch=128):
    """img: PIL RGB 图像; rows/cols: 每个 spot 在该图像上的像素坐标 (行, 列);
    patch_px: 以 spot 为中心的方形视野边长 (像素)。越界部分用白色填充 (并返回越界标记)。"""
    import torch
    from PIL import Image
    W, H = img.size; half = patch_px / 2.0
    feats = []; oob = np.zeros(len(rows), bool); buf = []
    for i, (r, c) in enumerate(zip(rows, cols)):
        l, t = int(round(c - half)), int(round(r - half)); rgt, btm = l + int(round(patch_px)), t + int(round(patch_px))
        if l < 0 or t < 0 or rgt > W or btm > H:
            oob[i] = True
            canvas = Image.new("RGB", (rgt - l, btm - t), (255, 255, 255))
            crop = img.crop((max(l, 0), max(t, 0), min(rgt, W), min(btm, H)))
            canvas.paste(crop, (max(0, -l), max(0, -t))); patch = canvas
        else:
            patch = img.crop((l, t, rgt, btm))
        buf.append(tf(patch))
        if len(buf) == batch or i == len(rows) - 1:
            with torch.inference_mode():
                x = torch.stack(buf).to(device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    f = model(x)
            feats.append(f.float().cpu().numpy()); buf = []
    F = np.concatenate(feats) if feats else np.zeros((0, 1536), np.float32)
    assert F.shape[1] == 1536, f"UNI 输出维度 {F.shape[1]} ≠ 1536, 请检查模型设置"
    return F.astype(np.float32), oob
