#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Watermark Remover GUI v2.1 - 可视化水印消除工具
============================================
功能:
  - 加载带水印图片 + 无水印参考图
  - 一键水印消除（自动检测）
  - 实时相似度分析（SSIM + PSNR）
  - 相似度阈值可调（滑块+输入框）
  - 不达标自动重试
  - 基于参考图的自监督模型训练
  - 可取消的训练/处理操作

依赖: tkinter, torch, opencv-python, numpy, pillow
"""

import os
import time
import threading
import traceback
import numpy as np
import cv2
from PIL import Image, ImageTk

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 路径常量 & 工具目录
# ============================================================

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "models", "inpainter.pt")

for d in [os.path.join(APP_DIR, "models")]:
    os.makedirs(d, exist_ok=True)


# ============================================================
# 中文路径 I/O
# ============================================================

def cv2_imread(fp):
    return cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)

def cv2_imwrite(fp, img):
    ext = os.path.splitext(fp)[1]
    ok, buf = cv2.imencode(ext, img)
    if ok: buf.tofile(fp)
    return ok


# ============================================================
# U-Net Inpainting 模型
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.c = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(True),
            nn.Conv2d(co, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(True),
        )
    def forward(self, x): return self.c(x)


class InpaintUNet(nn.Module):
    """轻量 U-Net: 输入(4ch=RGB+mask) -> 输出(3ch=修复图)"""
    def __init__(self, base=48):
        super().__init__()
        c = base; c2=c*2; c4=c*4; c8=c*8; c16=c*16
        self.e1 = DoubleConv(4, c);   self.e2 = DoubleConv(c, c2)
        self.e3 = DoubleConv(c2, c4); self.e4 = DoubleConv(c4, c8)
        self.mp = nn.MaxPool2d(2)
        self.bn = nn.Sequential(
            nn.Conv2d(c8, c16, 3, padding=1), nn.BatchNorm2d(c16), nn.ReLU(True),
            nn.Conv2d(c16, c16, 3, padding=1), nn.BatchNorm2d(c16), nn.ReLU(True),
        )
        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.d4 = DoubleConv(c16+c8, c8)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.d3 = DoubleConv(c8+c4, c4)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.d2 = DoubleConv(c4+c2, c2)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.d1 = DoubleConv(c2+c, c)
        self.head = nn.Sequential(
            nn.Conv2d(c, 64, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(32, 3, 1), nn.Sigmoid(),
        )

    def forward(self, img, mask):
        x = torch.cat([img * (1 - mask), mask], dim=1)
        e1=self.e1(x); e2=self.e2(self.mp(e1)); e3=self.e3(self.mp(e2)); e4=self.e4(self.mp(e3))
        b=self.bn(self.mp(e4))
        d4=self.d4(torch.cat([self.up4(b),e4],1))
        d3=self.d3(torch.cat([self.up3(d4),e3],1))
        d2=self.d2(torch.cat([self.up2(d3),e2],1))
        d1=self.d1(torch.cat([self.up1(d2),e1],1))
        out=self.head(d1)
        return out * (1 - mask) + img * mask


# ============================================================
# 水印检测
# ============================================================

def detect_watermark(img_bgr, threshold=30):
    h, w = img_bgr.shape[:2]; regions = []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    rh, rw = int(h*0.30), int(w*0.35); roi = gray[h-rh:, w-rw:]
    blur = cv2.GaussianBlur(roi, (21,21), 0)
    diff = cv2.absdiff(roi, blur)
    _, bm = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT,(5,5))
    bm = cv2.morphologyEx(bm, cv2.MORPH_CLOSE, k, iterations=3)
    bm = cv2.morphologyEx(bm, cv2.MORPH_OPEN, k, iterations=2)
    cnts, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        ap = np.vstack(cnts); x,y,cw,ch = cv2.boundingRect(ap)
        if cw > 20 and ch > 10: regions.append((w-rw+x, h-rh+y, cw, ch))
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    rhsv = hsv[h-rh:, w-rw:]; s,v = rhsv[:,:,1], rhsv[:,:,2]
    sb, vb = cv2.GaussianBlur(s,(21,21),0), cv2.GaussianBlur(v,(21,21),0)
    comb = cv2.bitwise_or(
        cv2.threshold(cv2.absdiff(s,sb), threshold*0.8,255,cv2.THRESH_BINARY)[1],
        cv2.threshold(cv2.absdiff(v,vb), threshold,255,cv2.THRESH_BINARY)[1])
    comb = cv2.morphologyEx(comb, cv2.MORPH_CLOSE, k, iterations=3)
    comb = cv2.morphologyEx(comb, cv2.MORPH_OPEN, k, iterations=2)
    c2, _ = cv2.findContours(comb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if c2:
        ap2 = np.vstack(c2); x2,y2,cw2,ch2 = cv2.boundingRect(ap2)
        ax2, ay2 = w-rw+x2, h-rh+y2
        if cw2>20 and ch2>10 and not any(
            max(0,min(ax2+cw2,r[0]+r[2])-max(ax2,r[0]))*
            max(0,min(ay2+ch2,r[1]+r[3])-max(ay2,r[1])) > cw2*ch2*0.5 for r in regions):
            regions.append((ax2,ay2,cw2,ch2))
    return regions


def make_mask(shape, regions, pad=5):
    m = np.zeros(shape[:2], np.uint8)
    for x,y,rw,rh in regions:
        m[max(0,y-pad):min(shape[0],y+rh+pad), max(0,x-pad):min(shape[1],x+rw+pad)] = 255
    return m


# ============================================================
# 图像修复引擎（传统算法 + AI 精修管线）
# ============================================================

class RepairEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None

    def ensure_model(self):
        if self.model is not None: return
        m = InpaintUNet(base=48).to(self.device)
        if os.path.exists(MODEL_PATH):
            try:
                sd = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
                m.load_state_dict(sd, strict=False)
            except Exception:
                pass
        self.model = m.eval()

    def repair(self, img_bgr, mask_bin):
        """完整修复 pipeline - 优化版"""
        self.ensure_model()
        h, w = img_bgr.shape[:2]; orig_f = img_bgr.astype(np.float32)

        # Stage 1: 多尺度 NS inpainting（减少尺度数量加速）
        filled = np.zeros_like(orig_f, dtype=np.float32)
        for rad in [15, 7, 3]:
            r = cv2.inpaint(img_bgr, mask_bin, rad, cv2.INPAINT_NS).astype(np.float32)
            wt = [0.15, 0.35, 0.50][[15,7,3].index(rad)]
            filled += r * wt

        # Stage 2: AI 精修
        with torch.no_grad():
            rgb = cv2.cvtColor(filled.astype(np.uint8), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
            it = torch.from_numpy(rgb).permute(2,0,1).unsqueeze(0).to(self.device)
            mt = torch.from_numpy((mask_bin.astype(np.float32)/255.)).unsqueeze(0).unsqueeze(0).to(self.device)
            out = self.model(it, mt)
            res = out.squeeze(0).permute(1,2,0).cpu().numpy()
            res = np.clip(res, 0, 1) * 255
            ai_out = cv2.cvtColor(res.astype(np.uint8), cv2.COLOR_RGB2BGR).astype(np.float32)

        # Stage 3: 后处理融合
        mf = (mask_bin > 127).astype(np.float32).reshape(h,w,1).repeat(3, axis=2)
        fk = max(11, min(h,w)//40)
        if fk % 2 == 0: fk += 1
        feather = np.clip(cv2.GaussianBlur(mf, (fk,fk), 0) * 1.3, 0, 1)
        feather[mf > 0.9] = 1.0

        smooth = cv2.bilateralFilter(ai_out.astype(np.uint8), 9, 75, 75).astype(np.float32)
        blended = orig_f * (1-mf) + smooth * mf

        # USM 锐化
        blurred = cv2.GaussianBlur(blended, (0,0), 1.5)
        sharpened = np.clip(blended + (blended - blurred) * 0.35, 0, 255)

        final = orig_f * (1-feather) + sharpened * feather
        return np.clip(final, 0, 255).astype(np.uint8)


# ============================================================
# 相似度计算
# ============================================================

def compute_similarity(result_img, reference_img, mask_bin):
    """
    计算水印区域的相似度
    返回: ssim_val (0~1), psnr_val (dB)
    只在掩码区域计算，排除非水印部分
    """
    mf = mask_bin > 127
    if mf.sum() < 100:
        return 1.0, 99.0

    # 提取掩码区域
    r_region = result_img[mf]
    ref_region = reference_img[mf]

    r_f = r_region.astype(np.float64) / 255.0
    ref_f = ref_region.astype(np.float64) / 255.0

    # --- PSNR ---
    mse = np.mean((r_f - ref_f) ** 2)
    psnr = float(10 * np.log10(1.0 / (mse + 1e-10)))

    # --- SSIM (简化版，逐通道平均) ---
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim_vals = []
    for ch in range(3):
        rc = result_img[:, :, ch][mf].astype(np.float64)
        refc = reference_img[:, :, ch][mf].astype(np.float64)
        mu_r, mu_ref = rc.mean(), refc.mean()
        sig_r, sig_ref = rc.std(), refc.std()
        cov = ((rc - mu_r) * (refc - mu_ref)).mean()
        num = (2 * mu_r * mu_ref + C1) * (2 * cov + C2)
        den = (mu_r ** 2 + mu_ref ** 2 + C1) * (sig_r ** 2 + sig_ref ** 2 + C2)
        ssim_vals.append(num / den)

    ssim = float(np.mean(ssim_vals))
    return ssim, psnr


# ============================================================
# 训练模块（支持取消 + 快速模式）
# ============================================================

class TrainCancelled(Exception):
    pass


def train_model(clean_img_bgr, wm_regions, epochs=15, batch_size=4,
                progress_callback=None, device="cpu", cancel_event=None):
    """
    基于 clean 参考图做自监督训练
    随机生成 mask 模拟各种缺失区域，让模型学会重建
    
    参数:
      epochs: 训练轮数（默认 15，约 2~5 分钟）
      batch_size: 批大小
      progress_callback(pct, msg): 进度回调
      cancel_event: threading.Event，设置后可外部取消训练
    """
    model = InpaintUNet(base=48).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 准备训练数据：从 clean 图裁剪 + 随机 mask
    clean_rgb = cv2.cvtColor(clean_img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
    h_orig, w_orig = clean_rgb.shape[:2]
    
    target_size = 512
    scale = min(target_size / w_orig, target_size / h_orig)
    nh, nw = int(h_orig * scale), int(w_orig * scale)
    clean_resized = cv2.resize(clean_rgb, (nw, nh))
    pad_h = target_size - nh; pad_w = target_size - nw
    if pad_h > 0 or pad_w > 0:
        clean_padded = np.pad(clean_resized, ((0,pad_h),(0,pad_w),(0,0)), mode='reflect')
    else:
        clean_padded = clean_resized

    clean_t = torch.from_numpy(clean_padded).permute(2, 0, 1).unsqueeze(0).to(device)

    batches_per_epoch = 16  # 每个 epoch 的批次数（减少以加速）
    total_steps = epochs * batches_per_epoch
    step_count = 0

    # 预生成随机种子加速
    rng = np.random.RandomState(42)

    for epoch in range(epochs):
        # 检查是否取消
        if cancel_event is not None and cancel_event.is_set():
            raise TrainCancelled("用户取消了训练")

        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for bi in range(batches_per_epoch):
            # 检查是否取消
            if cancel_event is not None and cancel_event.is_set():
                raise TrainCancelled("用户取消了训练")

            optimizer.zero_grad()

            # 随机生成 batch 个不同形状的 mask
            masks = []
            for _ in range(batch_size):
                mask_np = np.zeros((target_size, target_size), dtype=np.float32)

                # 策略1: 使用真实水印位置附近 (70%概率)
                if rng.random() < 0.7 and wm_regions:
                    rx, ry, rw, rh = wm_regions[rng.randint(len(wm_regions))]
                    sx = int(rx * nw / w_orig); sy = int(ry * nh / h_orig)
                    sw = min(int(rw * nw / w_orig), target_size - sx)
                    sh = min(int(rh * nh / h_orig), target_size - sy)
                    jitter = rng.randint(-20, 21)
                    cx = np.clip(sx + jitter, 0, target_size - 1)
                    cy = np.clip(sy + jitter, 0, target_size - 1)
                    ew = np.clip(sw + rng.randint(-15, 31), 20, target_size // 2)
                    eh = np.clip(sh + rng.randint(-10, 21), 10, target_size // 3)
                    x1 = max(0, cx); y1 = max(0, cy)
                    x2 = min(target_size, cx + ew); y2 = min(target_size, cy + eh)
                    mask_np[y1:y2, x1:x2] = 1.0
                else:
                    # 策略2: 随机矩形 (右下角偏好)
                    cx = rng.randint(target_size//2, target_size)
                    cy = rng.randint(target_size//2, target_size)
                    ew = rng.randint(40, target_size//2)
                    eh = rng.randint(25, target_size//3)
                    x1 = max(0, cx); y1 = max(0, cy)
                    x2 = min(target_size, cx + ew); y2 = min(target_size, cy + eh)
                    mask_np[y1:y2, x1:x2] = 1.0

                # 腐蚀边缘使其不规则
                kernel = np.ones((5,5),np.uint8)
                eroded = 1 - cv2.erode((1-mask_np).astype(np.uint8)*255, kernel, 
                                       iterations=rng.randint(0,3))
                mask_np = (eroded.astype(np.float32)/255.)

                masks.append(mask_np)

            mask_batch = torch.from_numpy(np.stack(masks)).unsqueeze(1).to(device)
            img_batch = clean_t.expand(batch_size, -1, -1, -1).clone()

            output = model(img_batch, mask_batch)

            # L1 + 高频感知损失
            l1_loss = F.l1_loss(output, img_batch)
            out_hf = output[:, :, 1:, :] - output[:, :, :-1, :]
            gt_hf = img_batch[:, :, 1:, :] - img_batch[:, :, :-1, :]
            hf_loss = F.l1_loss(out_hf, gt_hf)
            loss = l1_loss + 0.5 * hf_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
            step_count += 1

            # 每 2 步就更新进度（更频繁的反馈）
            if progress_callback and step_count % 2 == 0:
                pct = step_count / total_steps * 100
                progress_callback(pct, f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f}")

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)

        if progress_callback:
            pct = (epoch + 1) / epochs * 100
            progress_callback(pct, f"Epoch {epoch+1}/{epochs} 完成 | Loss: {avg_loss:.4f}")

    # 保存模型
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    sd = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save(sd, MODEL_PATH)
    print(f"[训练完成] 权重已保存到 {MODEL_PATH}")

    return model.eval()


# ============================================================
# 主窗口 GUI
# ============================================================

class WatermarkRemoverApp(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Watermark Remover v2.1")
        self.geometry("1150x780")
        self.configure(bg='#f0f0f0')

        # 状态数据
        self.input_path = tk.StringVar()
        self.ref_path = tk.StringVar()
        self.output_path = ""
        self.wm_image_tk = None
        self.ref_image_tk = None
        self.result_image_tk = None
        self.input_img = None       # BGR numpy
        self.ref_img = None         # BGR numpy
        self.result_img = None      # BGR numpy
        self.mask_bin = None
        self.wm_regions = []
        self.similarity_threshold = tk.DoubleVar(value=60.0)
        self.current_similarity = tk.StringVar(value="--")
        self.current_psnr = tk.StringVar(value="--")
        self.status_msg = tk.StringVar(value="就绪 - 请加载图片")
        self.is_processing = False
        
        # 取消事件
        self.cancel_event = threading.Event()

        self.engine = RepairEngine()
        self._build_ui()

    def _build_ui(self):
        # ===== 顶部控制栏 =====
        top = ttk.Frame(self, padding=8); top.pack(fill=tk.X)
        
        # 输入区
        inp_frame = ttk.LabelFrame(top, text="输入图片", padding=6); inp_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0,5))
        ttk.Entry(inp_frame, textvariable=self.input_path, width=44).pack(side=tk.LEFT, padx=3)
        ttk.Button(inp_frame, text="选择...", command=self._load_input).pack(side=tk.LEFT)

        ref_frame = ttk.LabelFrame(top, text="参考样图", padding=6); ref_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Entry(ref_frame, textvariable=self.ref_path, width=40).pack(side=tk.LEFT, padx=3)
        ttk.Button(ref_frame, text="选择...", command=self._load_ref).pack(side=tk.LEFT)

        # ===== 图片展示区 =====
        pic_frame = ttk.Frame(self); pic_frame.pack(fill=tk.BOTH, expand=True, pady=5, padx=8)

        # 三列布局
        self.wm_label = ttk.LabelFrame(pic_frame, text="带水印图片", padding=4)
        self.wm_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)
        self.wm_canvas = tk.Canvas(self.wm_label, bg='#e8e8e8', highlightthickness=0)
        self.wm_canvas.pack(fill=tk.BOTH, expand=True)

        self.ref_label = ttk.LabelFrame(pic_frame, text="参考样图", padding=4)
        self.ref_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)
        self.ref_canvas = tk.Canvas(self.ref_label, bg='#e8e8e8', highlightthickness=0)
        self.ref_canvas.pack(fill=tk.BOTH, expand=True)

        self.res_label = ttk.LabelFrame(pic_frame, text="处理结果", padding=4)
        self.res_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)
        self.res_canvas = tk.Canvas(self.res_label, bg='#e8e8e8', highlightthickness=0)
        self.res_canvas.pack(fill=tk.BOTH, expand=True)

        # ===== 控制面板 =====
        ctrl = ttk.Frame(self, padding=8); ctrl.pack(fill=tk.X, padx=8)

        # 左侧：相似度阈值
        thresh_lf = ttk.LabelFrame(ctrl, text="相似度阈值 (%)", padding=8); thresh_lf.pack(side=tk.LEFT, fill=tk.Y, padx=5)

        thresh_row = ttk.Frame(thresh_lf); thresh_row.pack(fill=tk.X)
        self.thresh_scale = ttk.Scale(thresh_row, from_=10, to=99, variable=self.similarity_threshold,
                                      orient=tk.HORIZONTAL, length=200,
                                      command=lambda _: self._on_thresh_change())
        self.thresh_scale.pack(side=tk.LEFT)
        self.thresh_entry = ttk.Entry(thresh_row, width=5, font=('Consolas',12,'bold'))
        self.thresh_entry.pack(side=tk.LEFT, padx=5)
        self.thresh_entry.insert(0, "60")
        self.thresh_entry.bind('<Return>', lambda _: self._apply_thresh_entry())

        ttk.Label(thresh_lf, text="低于此值视为消除失败，自动重试",
                  font=('Microsoft YaHei UI',8), foreground='#666').pack(anchor=tk.W, pady=(4,0))

        # 中间：按钮区
        btn_frame = ttk.Frame(ctrl); btn_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=20)

        self.remove_btn = ttk.Button(btn_frame, text="  水印消除  ", command=self._on_remove)
        self.remove_btn.pack(side=tk.LEFT, ipadx=14, ipady=6)

        self.train_btn = ttk.Button(btn_frame, text="  训练模型  ", command=self._on_train)
        self.train_btn.pack(side=tk.LEFT, padx=10, ipadx=10, ipady=6)

        # 取消按钮
        self.cancel_btn = ttk.Button(btn_frame, text="   取消   ", command=self._on_cancel,
                                     state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.LEFT, padx=5, ipady=6)

        self.save_btn = ttk.Button(btn_frame, text="  保存结果  ", command=self._save_result,
                                   state=tk.DISABLED)
        self.save_btn.pack(side=tk.LEFT, ipadx=10, ipady=6)

        # 右侧：相似度结果
        res_lf = ttk.LabelFrame(ctrl, text="分析结果", padding=8); res_lf.pack(side=tk.RIGHT, fill=tk.Y, padx=5)

        sim_row = ttk.Frame(res_lf); sim_row.pack(fill=tk.X)
        ttk.Label(sim_row, text="相似度:", font=('Microsoft YaHei UI',9)).pack(side=tk.LEFT)
        self.sim_value = ttk.Label(sim_row, textvariable=self.current_similarity,
                                  font=('Consolas',16,'bold'), foreground='#2196F3', width=8)
        self.sim_value.pack(side=tk.LEFT, padx=4)

        psnr_row = ttk.Frame(res_lf); psnr_row.pack(fill=tk.X, pady=2)
        ttk.Label(psnr_row, text="PSNR:", font=('Microsoft YaHei UI',9)).pack(side=tk.LEFT)
        self.psnr_value = ttk.Label(psnr_row, textvariable=self.current_psnr,
                                    font=('Consolas',13), foreground='#666', width=8)
        self.psnr_value.pack(side=tk.LEFT, padx=4)

        # ===== 底部状态栏 =====
        status_bar = ttk.Frame(self); status_bar.pack(fill=tk.X, side=tk.BOTTOM, padx=8, pady=3)
        ttk.Separator(status_bar, orient=tk.HORIZONTAL).pack(fill=tk.X)
        self.status_lbl = ttk.Label(status_bar, textvariable=self.status_msg,
                                    font=('Microsoft YaHei UI',9), foreground='#555',
                                    anchor=tk.W)
        self.status_lbl.pack(fill=tk.X, pady=(3,0))

        # 进度条
        self.progress = ttk.Progressbar(self, mode='determinate', length=400)
        self.progress.pack(fill=tk.X, padx=8, pady=(0,5))

        # 样式
        style = ttk.Style()
        style.configure('TButton', font=('Microsoft YaHei UI', 10))

    # ---- 回调 ----

    def _on_thresh_change(self):
        val = int(self.similarity_threshold.get())
        self.thresh_entry.delete(0, tk.END)
        self.thresh_entry.insert(0, str(val))

    def _apply_thresh_entry(self):
        try:
            v = float(self.thresh_entry.get())
            v = max(10, min(99, v))
            self.similarity_threshold.set(v)
        except ValueError:
            pass

    # ---- 取消操作 ----

    def _on_cancel(self):
        self.cancel_event.set()
        self.after(0, lambda: self.status_msg.set("正在取消..."))

    # ---- 图片加载 ----

    def _load_input(self):
        fp = filedialog.askopenfilename(title="选择带水印的图片",
                                        filetypes=[("图片","*.png *.jpg *.jpeg *.bmp *.webp *.tiff")])
        if not fp: return
        self.input_path.set(fp)
        self.input_img = cv2_imread(fp)
        if self.input_img is None:
            messagebox.showerror("错误", f"无法读取图片:\n{fp}")
            return
        self._show_image(self.input_img, self.wm_canvas, 420)
        self.status_msg.set(f"已加载: {os.path.basename(fp)} ({self.input_img.shape[1]}x{self.input_img.shape[0]})")

    def _load_ref(self):
        fp = filedialog.askopenfilename(title="选择无水印参考图",
                                        filetypes=[("图片","*.png *.jpg *.jpeg *.bmp *.webp *.tiff")])
        if not fp: return
        self.ref_path.set(fp)
        self.ref_img = cv2_imread(fp)
        if self.ref_img is None:
            messagebox.showerror("错误", f"无法读取参考图:\n{fp}")
            return
        self._show_image(self.ref_img, self.ref_canvas, 420)
        self.status_msg.set(f"已加载参考: {os.path.basename(fp)} ({self.ref_img.shape[1]}x{self.ref_img.shape[0]})")

    def _show_image(self, img_bgr, canvas, max_dim=420):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(max_dim / w, max_dim / h, 1.0)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        pil = Image.fromarray(resized)
        tkimg = ImageTk.PhotoImage(pil)
        canvas.delete("all")
        canvas.create_image(canvas.winfo_width()//2, canvas.winfo_height()//2, image=tkimg, anchor=tk.CENTER)
        canvas.image = tkimg

        if canvas == self.wm_canvas:
            self.wm_image_tk = tkimg
        elif canvas == self.ref_canvas:
            self.ref_image_tk = tkimg
        elif canvas == self.res_canvas:
            self.result_image_tk = tkimg

    # ---- 核心操作：水印消除 ----

    def _on_remove(self):
        if self.input_img is None or self.ref_img is None:
            messagebox.showwarning("提示", "请先加载「带水印图片」和「参考样图」")
            return
        if self.is_processing:
            return
        self.cancel_event.clear()
        threading.Thread(target=self._do_remove, daemon=True).start()

    def _do_remove(self):
        self.is_processing = True
        self.after(0, lambda: self.remove_btn.config(state=tk.DISABLED))
        self.after(0, lambda: self.train_btn.config(state=tk.DISABLED))
        self.after(0, lambda: self.cancel_btn.config(state=tk.NORMAL))
        self.after(0, lambda: self.status_msg.set("正在检测水印..."))

        try:
            img = self.input_img.copy()
            h, w = img.shape[:2]

            # 检测水印
            regions = detect_watermark(img, threshold=30)
            if not regions:
                self.after(0, lambda: messagebox.showinfo("提示", "未检测到水印区域。\n请尝试手动指定或降低灵敏度。"))
                return

            self.wm_regions = regions
            self.mask_bin = make_mask(img.shape, regions, pad=8)

            self.after(0, lambda: self.status_msg.set(
                f"检测到 {len(regions)} 个水印区域，开始消除..."))

            max_retries = 5
            best_result = None
            best_sim = -1
            best_psnr = 0

            for attempt in range(1, max_retries + 1):
                # 检查取消
                if self.cancel_event.is_set():
                    self.after(0, lambda: self.status_msg.set("已取消"))
                    return

                self.after(0, lambda a=attempt: self.progress.configure(value=a/max_retries*100))
                self.after(0, lambda a=attempt: self.status_msg.set(
                    f"消除中... 第 {a}/{max_retries} 次"))

                t0 = time.time()
                result = self.engine.repair(img, self.mask_bin)
                elapsed = time.time() - t0

                # 计算相似度（需要在相同尺寸上比较）
                ref_resized = cv2.resize(self.ref_img, (w, h)) if \
                    (self.ref_img.shape[1] != w or self.ref_img.shape[0] != h) else self.ref_img

                ssim_val, psnr_val = compute_similarity(result, ref_resized, self.mask_bin)
                sim_pct = ssim_val * 100

                print(f"[尝试 {attempt}] SSIM={sim_pct:.1f}%  PSNR={psnr_val:.1f}dB  耗时={elapsed:.1f}s")

                self.after(0, lambda s=sim_pct, p=psnr_val: (
                    self.current_similarity.set(f"{s:.1f}%"),
                    self.current_psnr.set(f"{p:.1f} dB"),
                ))

                if sim_pct >= self.similarity_threshold.get():
                    best_result = result
                    best_sim = sim_pct
                    best_psnr = psnr_val
                    self.after(0, lambda: self.progress.configure(value=100))
                    break

                if sim_pct > best_sim:
                    best_sim = sim_pct
                    best_psnr = psnr_val
                    best_result = result

            # 最终结果
            self.result_img = best_result
            self.after(0, lambda: self._show_image(best_result, self.res_canvas, 420))

            passed = best_sim >= self.similarity_threshold.get()
            color = '#4CAF50' if passed else '#FF5722'
            self.after(0, lambda: self.sim_value.configure(foreground=color))

            msg = f"完成! 相似度={best_sim:.1f}%  PSNR={best_psnr:.1f}dB"
            if not passed:
                msg += f"  (未达阈值 {self.similarity_threshold.get():.0f}%)"
            self.after(0, lambda m=msg: self.status_msg.set(m))

            self.after(0, lambda: self.save_btn.config(state=tk.NORMAL))

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("错误", f"处理失败:\n{traceback.format_exc()}"))
            self.after(0, lambda: self.status_msg.set("处理出错"))

        finally:
            self.is_processing = False
            self.after(0, lambda: self.remove_btn.config(state=tk.NORMAL))
            self.after(0, lambda: self.train_btn.config(state=tk.NORMAL))
            self.after(0, lambda: self.cancel_btn.config(state=tk.DISABLED))

    # ---- 核心操作：训练模型 ----

    def _on_train(self):
        if self.ref_img is None:
            messagebox.showwarning("提示", "请先加载参考样图（用于训练）")
            return
        if self.is_processing:
            return
        self.cancel_event.clear()
        threading.Thread(target=self._do_train, daemon=True).start()

    def _do_train(self):
        self.is_processing = True
        self.after(0, lambda: self.train_btn.config(state=tk.DISABLED))
        self.after(0, lambda: self.remove_btn.config(state=tk.DISABLED))
        self.after(0, lambda: self.cancel_btn.config(state=tk.NORMAL))
        self.after(0, lambda: self.status_msg.set("正在准备训练数据..."))

        def on_progress(pct, msg):
            self.after(0, lambda p=pct, m=msg: (
                self.progress.configure(value=min(p, 99.9)),
                self.status_msg.set(m)
            ))

        try:
            # 用输入图的水印区域作为训练参考位置
            tmp_regions = []
            if self.input_img is not None:
                tmp_regions = detect_watermark(self.input_img, threshold=30)

            train_model(
                self.ref_img, tmp_regions,
                epochs=15,          # 默认 15 个 epoch（约 2~5 分钟）
                batch_size=4,
                progress_callback=on_progress,
                device=self.engine.device,
                cancel_event=self.cancel_event
            )

            # 训练完成后重新加载引擎中的模型
            self.engine.model = None
            self.after(0, lambda: self.progress.configure(value=100))
            self.after(0, lambda: self.status_msg.set("训练完成! 现在可以点击「水印消除」了"))

        except TrainCancelled:
            self.after(0, lambda: self.status_msg.set("训练已取消"))
            self.after(0, lambda: self.progress.configure(value=0))

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("训练错误", str(traceback.format_exc())))
            self.after(0, lambda: self.status_msg.set("训练出错"))

        finally:
            self.is_processing = False
            self.after(0, lambda: self.train_btn.config(state=tk.NORMAL))
            self.after(0, lambda: self.remove_btn.config(state=tk.NORMAL))
            self.after(0, lambda: self.cancel_btn.config(state=tk.DISABLED))

    # ---- 保存结果 ----

    def _save_result(self):
        if self.result_img is None:
            return
        fp = filedialog.asksaveasfilename(defaultextension=".png",
                                          filetypes=[("PNG","*.png"),("JPEG","*.jpg")],
                                          initialfile="removed_watermark.png")
        if fp:
            cv2_imwrite(fp, self.result_img)
            self.output_path = fp
            self.status_msg.set(f"已保存: {os.path.basename(fp)}")
            messagebox.showinfo("成功", f"结果已保存到:\n{fp}")


# ============================================================
# 入口
# ============================================================

if __name__ == '__main__':
    app = WatermarkRemoverApp()
    app.mainloop()
