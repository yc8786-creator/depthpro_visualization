import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

def normalize_depth(d):
    """归一化深度数据 (忽略 NaN) 到 [0,1]"""
    valid = np.isfinite(d)
    if np.sum(valid) == 0:
        return np.zeros_like(d)
    vmin, vmax = np.nanmin(d[valid]), np.nanmax(d[valid])
    norm = (d - vmin) / (vmax - vmin + 1e-8)
    return np.clip(norm, 0, 1)

# === 路径 ===
gt_path = "/home/pigmi/Documents/projects/Pipeline_endoDAC/EndoDAC-main/splits/endovis/gt_depths_kf1_all_meters2.npz"
endodac_dir = "/home/pigmi/Documents/projects/EndoDAC_clean/debug_output2"
depthpro_path = "/home/pigmi/Documents/projects/Depth Pro/data/pred_depths_depthpro_mm.npz"
depthanything_dir = "/home/pigmi/Documents/projects/Depth Pro/depth_anything_outputs"

# === 加载数据 ===
gt_data = np.load(gt_path, allow_pickle=True)["data"]
depthpro_data = np.load(depthpro_path, allow_pickle=True)["data"] / 1000.0  # mm → m

# === 参数 ===
MIN_DEPTH = 1e-3
MAX_DEPTH = 2.0
DILATE_RADIUS = 3
frame_indices = [91, 90, 193, 88, 104, 92, 196, 169, 161, 87]
save_dir = "./compare_masked_color_4models"
os.makedirs(save_dir, exist_ok=True)

plt.style.use("dark_background")

for idx in frame_indices:
    print(f"Processing frame {idx}...")

      # ---- 读取数据 ----
    gt = gt_data[idx]
    endo_path = os.path.join(endodac_dir, f"{idx:010d}.npy")
    depth_anything_path = os.path.join(depthanything_dir, f"{idx:010d}_depth.npy")

    if not os.path.exists(endo_path):
        print(f"⚠️ Missing EndoDAC: {endo_path}")
        continue
    if not os.path.exists(depth_anything_path):
        print(f"⚠️ Missing Depth Anything: {depth_anything_path}")
        continue

    endo = np.load(endo_path)
    pro = depthpro_data[idx]
    da = np.load(depth_anything_path)

    # ⚠️ Depth Anything 输出通常是 inverse depth，需要反转
    da = 1.0 / (da + 1e-8)

    # ---- 尺寸对齐 ----
    h, w = gt.shape
    endo = cv2.resize(endo, (w, h))
    pro = cv2.resize(pro, (w, h))
    da = cv2.resize(da, (w, h))


    # ---- mask ----
    mask = np.logical_and(gt > MIN_DEPTH, gt < MAX_DEPTH).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DILATE_RADIUS, DILATE_RADIUS))
    mask_dilated = cv2.dilate(mask, kernel)

    # ---- 应用 mask ----
    gt_masked = np.where(mask_dilated, gt, np.nan)
    endo_masked = np.where(mask_dilated, endo, np.nan)
    pro_masked = np.where(mask_dilated, pro, np.nan)
    da_masked = np.where(mask_dilated, da, np.nan)

    # === 深度归一化到 [0,1] 后可视化 ===
    gt_norm = normalize_depth(gt_masked)
    endo_norm = normalize_depth(endo_masked)
    pro_norm = normalize_depth(pro_masked)
    da_norm = normalize_depth(da_masked)

    # === 4 图拼接可视化 ===
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    axes[0].imshow(gt_norm, cmap="plasma")
    axes[0].set_title("GT", color="white")

    axes[1].imshow(endo_norm, cmap="plasma")
    axes[1].set_title("EndoDAC", color="white")

    axes[2].imshow(pro_norm, cmap="plasma")
    axes[2].set_title("DepthPro", color="white")

    axes[3].imshow(da_norm, cmap="plasma")
    axes[3].set_title("DepthAnything", color="white")

    for ax in axes:
        ax.axis("off")

    plt.suptitle(f"Frame {idx} (masked, 4-model comparison)", fontsize=10, color="white")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"compare_masked_4models_{idx:010d}.png"),
                dpi=200, facecolor="black", bbox_inches="tight", pad_inches=0)
    plt.close()

    # === Histogram ===
    plt.figure(figsize=(5, 3), facecolor="black")
    bins = 50
    plt.hist(gt_masked[mask_dilated > 0].ravel(), bins=bins, alpha=0.6, label="GT", color="dodgerblue")
    plt.hist(endo_masked[mask_dilated > 0].ravel(), bins=bins, alpha=0.6, label="EndoDAC", color="orange")
    plt.hist(pro_masked[mask_dilated > 0].ravel(), bins=bins, alpha=0.6, label="DepthPro", color="limegreen")
    plt.hist(da_masked[mask_dilated > 0].ravel(), bins=bins, alpha=0.6, label="DepthAnything", color="violet")

    plt.xlabel("Depth (m)", color="white")
    plt.ylabel("Count", color="white")
    plt.title(f"Histogram (Frame {idx})", color="white", fontsize=10)
    plt.legend(facecolor="black", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"hist_4models_{idx:010d}.png"),
                dpi=200, facecolor="black", bbox_inches="tight", pad_inches=0)
    plt.close()

    print(f"✅ Saved 4-model comparison for Frame {idx}")

print("🎯 All results saved in:", save_dir)
