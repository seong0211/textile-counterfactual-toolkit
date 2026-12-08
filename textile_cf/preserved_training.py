"""Preserved research implementation; configured by training.py.
Function/class bodies are copied unchanged from the audited experiment snapshot.
The original machine-specific main block and notebook display import are omitted.
Legacy run_test_once means training validation, not the held-out evaluation set.
"""
import os
import time
import random
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
from torch.utils.data import Dataset, DataLoader

def display(fig):
    """Notebook display disabled in the command-line distribution."""
    pass

IMAGENET_MEAN = [0.485, 0.456, 0.406]

IMAGENET_STD  = [0.229, 0.224, 0.225]

TARGET_CLS = 7

CLASS_NAMES = [
    "정상", "봉비", "봉탈", "찝힘", "꿀렁",
    "실뜸", "퍼커링", "오염및손상", "바늘자국", "밑실보임", "이중박음"
]

PMOD_CAP = 0.99

def get_transform(img_size: int = 224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")

def multi_image_transform(img):
    t = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return t(img).unsqueeze(0)

def pixel_to_255(tensor_img):
    dev = tensor_img.device
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std  = torch.tensor(IMAGENET_STD,  device=dev).view(1, 3, 1, 1)
    img_01  = torch.clamp(tensor_img * std + mean, 0, 1)
    img_255 = torch.clamp(img_01 * 255.0, 0, 255).round()
    return img_255

def pixel_from_255(img_255):
    dev = img_255.device
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std  = torch.tensor(IMAGENET_STD,  device=dev).view(1, 3, 1, 1)
    img_01   = (img_255 / 255.0)
    img_norm = (img_01 - mean) / std
    return img_norm

def compute_pix_changed(original_norm, modified_norm, thr: float = 0.01):
    diff = (modified_norm - original_norm).abs()
    channel_changed = (diff > thr)
    pix_changed = (channel_changed.sum(dim=1) > 0).sum().item()
    return pix_changed

def compute_pix_changed_per_sample(original_norm, modified_norm, thr: float = 0.01):
    diff = (modified_norm - original_norm).abs()           # (B,3,H,W)
    channel_changed = diff > thr                           # (B,3,H,W)
    pix_changed = channel_changed.sum(dim=1) > 0           # (B,H,W)
    pix_per_sample = pix_changed.view(pix_changed.size(0), -1).sum(dim=1)  # (B,)
    return pix_per_sample

def reset_unet_weights(model):
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)

def show_input_tensor_inline(input_tensor, title="Input image"):
    plt.style.use('default')

    if input_tensor.dim() == 4:
        img = input_tensor[0].detach().cpu()
    elif input_tensor.dim() == 3:
        img = input_tensor.detach().cpu()
    else:
        raise ValueError(f"지원하지 않는 텐서 차원: {input_tensor.shape}")

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img_01 = torch.clamp(img * std + mean, 0, 1)

    img_np = img_01.permute(1, 2, 0).numpy()

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img_np)
    ax.set_title(title)
    ax.axis('off')

    display(fig)
    plt.close(fig)

def save_tensor_as_image(input_tensor, save_path):
    if input_tensor.dim() == 4:
        img = input_tensor[0].detach().cpu()
    elif input_tensor.dim() == 3:
        img = input_tensor.detach().cpu()
    else:
        raise ValueError(f"지원하지 않는 텐서 차원: {input_tensor.shape}")

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img_01 = torch.clamp(img * std + mean, 0, 1)

    img_np = (img_01.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    Image.fromarray(img_np).save(save_path)

def save_diff_heatmap_255(orig_255, mod_255, save_path):
    """
    0~255 스케일의 두 이미지(orig_255, mod_255)의 차이를
    채널 평균 절댓값으로 계산해서 히트맵 + 오른쪽 colorbar로 저장.
    orig_255, mod_255: (3,H,W) 또는 (1,3,H,W)
    """
    if orig_255.dim() == 4:
        o = orig_255[0].detach().cpu()
    elif orig_255.dim() == 3:
        o = orig_255.detach().cpu()
    else:
        raise ValueError(f"지원하지 않는 텐서 차원: {orig_255.shape}")

    if mod_255.dim() == 4:
        m = mod_255[0].detach().cpu()
    elif mod_255.dim() == 3:
        m = mod_255.detach().cpu()
    else:
        raise ValueError(f"지원하지 않는 텐서 차원: {mod_255.shape}")

    diff = (m - o).abs().mean(dim=0)        # 0~255
    diff_norm = (diff / 255.0).numpy()      # 0~1

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(diff_norm, cmap="jet", vmin=0.0, vmax=1.0)
    ax.set_axis_off()

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized RGB difference (0–1)")

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

def make_run_save_dir(base_dir, target_cls_idx):
    os.makedirs(base_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if 0 <= target_cls_idx < len(CLASS_NAMES):
        cls_name = CLASS_NAMES[target_cls_idx]
    else:
        cls_name = f"class{target_cls_idx}"

    run_dir_name = f"{timestamp}_{cls_name}"
    run_dir = os.path.join(base_dir, run_dir_name)

    test_dir = os.path.join(run_dir, "test")
    os.makedirs(test_dir, exist_ok=True)

    print(f"[INFO] Run save directory created: {run_dir}")
    return run_dir

def plot_metrics_per_epoch_separate(
    result_dir,
    train_losses,
    test_losses,
    train_rewards,
    test_rewards,
    train_changed_pixels,
    test_changed_pixels
):
    """
    ✅ Train/Test 그래프를 '따로' 저장
    - loss_train_curve.png / loss_test_curve.png
    - reward_train_curve.png / reward_test_curve.png
    - changed_pixels_train_curve.png / changed_pixels_test_curve.png
    """
    os.makedirs(result_dir, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    # ---- Loss (Train)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, train_losses, label="Train loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Train Loss per Epoch")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(result_dir, "loss_train_curve.png"))
    plt.close(fig)

    # ---- Loss (Test)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, test_losses, label="Test loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Test Loss per Epoch")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(result_dir, "loss_test_curve.png"))
    plt.close(fig)

    # ---- Reward (Train)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, train_rewards, label="Train reward")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Reward")
    ax.set_title("Train Reward per Epoch")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(result_dir, "reward_train_curve.png"))
    plt.close(fig)

    # ---- Reward (Test)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, test_rewards, label="Test reward")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Reward")
    ax.set_title("Test Reward per Epoch")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(result_dir, "reward_test_curve.png"))
    plt.close(fig)

    # ---- Changed Pixels (Train)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, train_changed_pixels, label="Train changed pixels")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Changed pixels (mean)")
    ax.set_title("Train Changed Pixels per Epoch")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(result_dir, "changed_pixels_train_curve.png"))
    plt.close(fig)

    # ---- Changed Pixels (Test)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, test_changed_pixels, label="Test changed pixels")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Changed pixels (mean)")
    ax.set_title("Test Changed Pixels per Epoch")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(result_dir, "changed_pixels_test_curve.png"))
    plt.close(fig)

class NormalFabricDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        img_size: int = 224,
        extensions=(".png", ".jpg", ".jpeg", ".bmp")
    ):
        self.root_dir   = root_dir
        self.img_size   = img_size
        self.extensions = extensions
        self.transform  = get_transform(img_size)

        self.image_paths = []
        for fname in sorted(os.listdir(root_dir)):
            if fname.lower().endswith(self.extensions):
                self.image_paths.append(os.path.join(root_dir, fname))

        if len(self.image_paths) == 0:
            raise RuntimeError(f"[NormalFabricDataset] No images found in {root_dir}")

        print(f"[NormalFabricDataset] Found {len(self.image_paths)} images in {root_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img      = load_image(img_path)
        img_t    = self.transform(img)
        return img_t, img_path

def create_normal_dataloader(
    root_dir: str,
    batch_size: int = 32,
    img_size: int = 224,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
):
    dataset = NormalFabricDataset(root_dir=root_dir, img_size=img_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return loader

def create_test_dataloader(
    test_root: str,
    img_size: int = 224,
    batch_size: int = 10,
):
    test_dataset = NormalFabricDataset(root_dir=test_root, img_size=img_size)
    if len(test_dataset) != 10:
        print(f"[WARN] Test dataset size = {len(test_dataset)} (expected 10)")

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    return test_loader

class DoubleConv(nn.Module):
    """(Conv -> BN -> ReLU) * 2"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)

class Down(nn.Module):
    """Downscale with maxpool then double conv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )

    def forward(self, x):
        return self.net(x)

class Up(nn.Module):
    """
    Upscale then concat with skip, then double conv
    - ConvTranspose2d를 사용(learnable upsampling)
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # in_ch는 (skip + upsampled)의 concat 채널 수가 아니라,
        # upsample 입력 채널 수 기준으로 설정합니다.
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)  # concat 후 in_ch로 들어옴

    def forward(self, x, skip):
        x = self.up(x)  # (B, in_ch/2, H*2, W*2)

        # 혹시라도 홀수/반올림으로 크기가 안 맞으면 pad로 정렬
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_y != 0 or diff_x != 0:
            x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2,
                          diff_y // 2, diff_y - diff_y // 2])

        x = torch.cat([skip, x], dim=1)  # channel concat
        return self.conv(x)

class UNetRGBAction(nn.Module):
    """
    U-Net backbone + RGB별 3-action head
    출력:
      r_prob, g_prob, b_prob: (B,3,H,W)  (dec/inc/keep 등 3-class 확률맵)
    """
    def __init__(self, in_channels=3, base=64, head_softmax=True):
        super().__init__()
        self.head_softmax = head_softmax
        self.softmax = nn.Softmax(dim=1)

        # Encoder
        self.inc   = DoubleConv(in_channels, base)         # 64
        self.down1 = Down(base, base * 2)                  # 128
        self.down2 = Down(base * 2, base * 4)              # 256
        self.down3 = Down(base * 4, base * 8)              # 512
        self.down4 = Down(base * 8, base * 16)             # 1024 (bottleneck)

        # Decoder (mirror)
        self.up1 = Up(base * 16, base * 8)                 # 1024 -> 512
        self.up2 = Up(base * 8,  base * 4)                 # 512  -> 256
        self.up3 = Up(base * 4,  base * 2)                 # 256  -> 128
        self.up4 = Up(base * 2,  base)                     # 128  -> 64

        # RGB별 3-class head
        self.head_r = nn.Conv2d(base, 3, kernel_size=1)
        self.head_g = nn.Conv2d(base, 3, kernel_size=1)
        self.head_b = nn.Conv2d(base, 3, kernel_size=1)

    def forward(self, x):
        # Encoder with skip saves
        x1 = self.inc(x)     # (B,64,H,W)
        x2 = self.down1(x1)  # (B,128,H/2,W/2)
        x3 = self.down2(x2)  # (B,256,H/4,W/4)
        x4 = self.down3(x3)  # (B,512,H/8,W/8)
        x5 = self.down4(x4)  # (B,1024,H/16,W/16)

        # Decoder with skip concat
        x = self.up1(x5, x4)  # (B,512,H/8,W/8)
        x = self.up2(x,  x3)  # (B,256,H/4,W/4)
        x = self.up3(x,  x2)  # (B,128,H/2,W/2)
        x = self.up4(x,  x1)  # (B,64,H,W)

        r = self.head_r(x)    # (B,3,H,W)
        g = self.head_g(x)
        b = self.head_b(x)

        if self.head_softmax:
            r = self.softmax(r)
            g = self.softmax(g)
            b = self.softmax(b)

        return r, g, b

class CNN(nn.Module):
    def __init__(self, num_classes=11, use_imagenet=False):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if use_imagenet else None
        self.backbone = resnet50(weights=weights)

        in_feats = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_feats, num_classes)

    def forward(self, x):
        return self.backbone(x)

def load_resnet50_checkpoint_into_cnn(cnn: CNN, ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location=device)

    base_model = cnn.module if isinstance(cnn, nn.DataParallel) else cnn

    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    # DataParallel로 저장된 경우 module. 제거
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {
            k.replace("module.", "", 1): v
            for k, v in state_dict.items()
        }

    # CNN wrapper 형태로 저장된 경우 backbone. 제거
    if any(k.startswith("backbone.") for k in state_dict.keys()):
        state_dict = {
            k.replace("backbone.", "", 1): v
            for k, v in state_dict.items()
        }

    missing, unexpected = base_model.backbone.load_state_dict(state_dict, strict=False)

    print(f"[INFO] Loaded ResNet50 checkpoint from: {ckpt_path}")
    if missing:
        print("[WARN] Missing keys:", missing)
    if unexpected:
        print("[WARN] Unexpected keys:", unexpected)

def apply_segmentation_actions_255(
    original_img_norm,
    r_out, g_out, b_out,
    K=255,
    change_threshold=0,
    keep_threshold=0.4,
    epsilon=0.3,
    explore_mode="uniform",
    logits=False,
    seed=None
):
    if seed is not None:
        torch.manual_seed(seed)

    dev = original_img_norm.device
    img_255 = pixel_to_255(original_img_norm)

    def process_channel(probs):
        if logits:
            probs = torch.softmax(probs, dim=1)

        dec_p  = probs[:, 0]
        inc_p  = probs[:, 1]
        keep_p = probs[:, 2]

        score = inc_p - dec_p

        keep_mask = (keep_p >= keep_threshold)
        score = torch.where(keep_mask, torch.zeros_like(score), score)

        base_action = torch.full_like(score, 2, dtype=torch.long)
        base_action[score > 0] = 1
        base_action[score < 0] = 0

        # ✅ epsilon이 0이면 랜덤 탐험 자체를 “완전히” 스킵
        if epsilon <= 0.0:
            final_action = base_action
        else:
            if explore_mode == "uniform":
                random_action = torch.randint(low=0, high=3, size=base_action.shape, device=dev)
            else:
                flat = probs.permute(0, 2, 3, 1).reshape(-1, 3)
                sampled = torch.multinomial(flat, 1).reshape(base_action.shape)
                random_action = sampled

            explore_mask = (torch.rand(base_action.shape, device=dev) < epsilon)
            final_action = torch.where(explore_mask, random_action, base_action)

        magnitude = (score.abs() * K)
        offset = torch.zeros_like(score)
        offset[final_action == 0] = -magnitude[final_action == 0]
        offset[final_action == 1] =  magnitude[final_action == 1]

        offset = torch.where(
            offset.abs() >= change_threshold,
            offset,
            torch.tensor(0.0, device=dev)
        )

        return final_action.unsqueeze(1), offset

    r_idx, off_r = process_channel(r_out)
    g_idx, off_g = process_channel(g_out)
    b_idx, off_b = process_channel(b_out)

    mod_255 = img_255.clone()
    mod_255[:, 0] = torch.clamp(mod_255[:, 0] + off_r, 0, 255)
    mod_255[:, 1] = torch.clamp(mod_255[:, 1] + off_g, 0, 255)
    mod_255[:, 2] = torch.clamp(mod_255[:, 2] + off_b, 0, 255)

    modified_norm = pixel_from_255(mod_255)
    return img_255, mod_255, modified_norm, (r_idx, g_idx, b_idx)

def train_one_epoch(
    unet,
    classifier,
    train_loader,
    optimizer,
    device,
    epsilon_train: float = 0.3,
):
    unet.train()
    classifier.eval()

    epoch_loss = 0.0
    epoch_reward = 0.0
    epoch_mse = 0.0
    epoch_changed_pix = 0.0
    epoch_pmod = 0.0  # ✅ 에폭 평균 modified_prob(캡 적용된 값)
    n_batches = 0

    pbar = tqdm(train_loader, desc="[Train]")

    for imgs, paths in pbar:
        imgs = imgs.to(device)

        with torch.no_grad():
            logits_ori = classifier(imgs)
            probs_ori  = torch.softmax(logits_ori, dim=1)
            p_ori      = probs_ori[:, TARGET_CLS]

        r_out, g_out, b_out = unet(imgs)

        _, _, modified_norm, _ = apply_segmentation_actions_255(
            original_img_norm=imgs,
            r_out=r_out, g_out=g_out, b_out=b_out,
            K=255,
            change_threshold=5,
            keep_threshold=0.4,
            epsilon=epsilon_train,
            explore_mode="uniform",
            logits=False,
            seed=None,
        )

        logits_mod = classifier(modified_norm)
        probs_mod  = torch.softmax(logits_mod, dim=1)

        # ✅ loss식에 들어갈 modified prob 상한 적용
        p_mod_raw = probs_mod[:, TARGET_CLS]
        p_mod     = torch.clamp(p_mod_raw, max=PMOD_CAP)

        reward = p_mod - p_ori

        mse_per_pixel  = F.mse_loss(modified_norm, imgs, reduction="none") # 전체에 대한 mse를 반환함
        mse_per_sample = mse_per_pixel.view(mse_per_pixel.size(0), -1).mean(dim=1) # 샘플이 batch_size개 만큼 있는데, 각 샘플의 mse의 평균을 반환함

        pix_changed_per_sample = compute_pix_changed_per_sample(imgs, modified_norm, thr=0.01).float() # threshold=0.01 넘게 변화한 픽셀 개수애 대해서 반환하는데, batch_size개 만큼 반환함 
        
        denom = 1.0 + 10.0 * mse_per_sample
        loss_per_sample = 1.0 - (reward / denom)
        loss = loss_per_sample.mean() # 모든 샘플을 통해 값을 추출하고 loss로 설정

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        epoch_reward += reward.mean().item()
        epoch_mse += mse_per_sample.mean().item()
        epoch_changed_pix += pix_changed_per_sample.mean().item()
        epoch_pmod += p_mod.mean().item()
        n_batches += 1

        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            reward=f"{reward.mean().item():.4f}",
            p_mod=f"{p_mod.mean().item():.4f}",
            chg_pix=f"{pix_changed_per_sample.mean().item():.1f}"
        )

    epoch_loss /= max(n_batches, 1)
    epoch_reward /= max(n_batches, 1)
    epoch_mse /= max(n_batches, 1)
    epoch_changed_pix /= max(n_batches, 1)
    epoch_pmod /= max(n_batches, 1)

    print(
        f"[Train] epoch done | loss: {epoch_loss:.4f}, "
        f"reward: {epoch_reward:.4f}, p_mod(mean): {epoch_pmod:.4f}, "
        f"mse: {epoch_mse:.6f}, changed_pix: {epoch_changed_pix:.1f}"
    )

    # ✅ p_mod 평균까지 반환
    return epoch_loss, epoch_reward, epoch_mse, epoch_changed_pix, epoch_pmod

def run_test_once(
    unet,
    classifier,
    test_loader,
    device,
    epsilon_for_test: float = 0.0,
    save_root: str = None,
    epoch: int = None,
    save_images: bool = False,
):
    unet.eval()
    classifier.eval()

    all_results = []
    all_test_loss = []
    all_reward = []
    all_mse = []
    all_pix_changed = []

    test_save_dir = None
    if save_root is not None and save_images:
        epoch_tag = f"epoch{epoch:05d}" if epoch is not None else "epoch"
        test_save_dir = os.path.join(save_root, epoch_tag)
        os.makedirs(test_save_dir, exist_ok=True)

    test_rows = []

    with torch.no_grad():
        for imgs, paths in test_loader:
            imgs = imgs.to(device)

            logits_ori = classifier(imgs)
            probs_ori  = torch.softmax(logits_ori, dim=1)
            p_ori      = probs_ori[:, TARGET_CLS]

            r_out, g_out, b_out = unet(imgs)

            img_255, mod_255, modified_norm, _ = apply_segmentation_actions_255(
                original_img_norm=imgs,
                r_out=r_out, g_out=g_out, b_out=b_out,
                K=255,
                change_threshold=5,
                keep_threshold=0.4,
                epsilon=epsilon_for_test,
                explore_mode="uniform",
                logits=False,
                seed=None,
            )

            logits_mod = classifier(modified_norm)
            probs_mod  = torch.softmax(logits_mod, dim=1)

            # ✅ test에서도 loss식에 들어갈 modified prob 상한 적용
            p_mod_raw = probs_mod[:, TARGET_CLS]
            p_mod     = torch.clamp(p_mod_raw, max=PMOD_CAP)

            pix_changed = compute_pix_changed_per_sample(imgs, modified_norm)  # (B,)
            all_pix_changed.append(pix_changed.cpu())

            reward = p_mod - p_ori

            mse_per_pixel  = F.mse_loss(modified_norm, imgs, reduction="none")
            mse_per_sample = mse_per_pixel.view(mse_per_pixel.size(0), -1).mean(dim=1)

            denom = 1.0 + 10.0 * mse_per_sample
            loss_per_sample = 1.0 - (reward / denom)

            all_test_loss.append(loss_per_sample.cpu())
            all_reward.append(reward.cpu())
            all_mse.append(mse_per_sample.cpu())

            for i in range(imgs.size(0)):
                modified_single = modified_norm[i].unsqueeze(0)
                file_name = os.path.basename(paths[i])
                base_name = os.path.splitext(file_name)[0]

                # ✅ 100 epoch마다만 저장
                if test_save_dir is not None and save_images:
                    save_path = os.path.join(test_save_dir, f"{base_name}_modified.png")
                    save_tensor_as_image(modified_single, save_path)

                    diff_path = os.path.join(test_save_dir, f"{base_name}_diff.png")
                    save_diff_heatmap_255(
                        img_255[i].unsqueeze(0),
                        mod_255[i].unsqueeze(0),
                        diff_path
                    )

                result = {
                    "path": paths[i],
                    "p_ori": float(p_ori[i].item()),
                    "p_mod": float(p_mod[i].item()),
                    "delta": float((p_mod[i] - p_ori[i]).item()),
                    "pix_changed": int(pix_changed[i].item()),
                }
                all_results.append(result)

                row = {
                    "epoch": int(epoch) if epoch is not None else -1,
                    "image": os.path.basename(paths[i]),
                    "loss": float(loss_per_sample[i].item()),
                    "pixels_changed": int(pix_changed[i].item()),
                    "original_prob": float(p_ori[i].item()),
                    "modified_prob": float(p_mod[i].item()),
                    "reward_change": float(reward[i].item()),
                }
                test_rows.append(row)

    test_loss = torch.cat(all_test_loss).mean().item()
    mean_reward = torch.cat(all_reward).mean().item()
    mean_mse = torch.cat(all_mse).mean().item()
    mean_changed_pix = torch.cat(all_pix_changed).float().mean().item()

    print("\n================ TEST RESULT (epsilon = "
          f"{epsilon_for_test:.2f}) ================\n")
    print(
        f"[Test] mean loss: {test_loss:.4f}, "
        f"mean reward: {mean_reward:.4f}, "
        f"mean mse: {mean_mse:.6f}, "
        f"mean changed_pix: {mean_changed_pix:.1f}"
    )

    return all_results, test_loss, mean_reward, mean_mse, mean_changed_pix, test_rows

def run_for_target_class(
    target_cls_idx: int,
    device,
    train_root: str,
    test_root: str,
    ckpt_path: str,
    num_epochs: int = 100000,
    patience: int = 500,
    init_epsilon: float = 0.6,
):
    global TARGET_CLS
    TARGET_CLS = target_cls_idx

    print("\n" + "=" * 80)
    if 0 <= target_cls_idx < len(CLASS_NAMES):
        print(f"[RUN] Start training for target class {target_cls_idx} ({CLASS_NAMES[target_cls_idx]})")
    else:
        print(f"[RUN] Start training for target class {target_cls_idx}")
    print("=" * 80 + "\n")

    train_loader = create_normal_dataloader(
        root_dir=train_root,
        batch_size=32,
        img_size=224,
        shuffle=True,
        num_workers=0,
    )

    test_loader = create_test_dataloader(
        test_root=test_root,
        img_size=224,
        batch_size=11,  # 테스트 11장 한 번에
    )

    # unet = U-NetVGG19().to(device)
    unet = UNetRGBAction(in_channels=3, base=64, head_softmax=True).to(device)
    cnn = CNN(num_classes=11, use_imagenet=False).to(device)

    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"[INFO] Using DataParallel with {torch.cuda.device_count()} GPUs")
        unet = nn.DataParallel(unet)
        cnn = nn.DataParallel(cnn)

    load_resnet50_checkpoint_into_cnn(cnn, ckpt_path, device)

    for p in cnn.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(unet.parameters(), lr=1e-4)

    epsilon_train = init_epsilon
    best_loss = float("inf")
    no_improve_epochs = 0

    run_save_dir = make_run_save_dir(BASE_SAVE_DIR, target_cls_idx)
    result_dir = os.path.join(run_save_dir, "result")
    os.makedirs(result_dir, exist_ok=True)

    weight_dir = os.path.join(run_save_dir, "weight")
    os.makedirs(weight_dir, exist_ok=True)
    
    test_root = os.path.join(run_save_dir, "test")
    os.makedirs(test_root, exist_ok=True)

    best_ckpt_path = os.path.join(weight_dir, "unet_best.pth")
    best_epoch = -1

    # ---- 그래프용 기록
    train_losses = []
    test_losses = []
    train_rewards = []
    test_rewards = []
    train_changed_pixels = []
    test_changed_pixels = []

    # ✅ train 에폭 평균 엑셀 저장용
    train_epoch_rows = []
    train_epoch_path = os.path.join(run_save_dir, "train_epoch_result.xlsx")

    # 기존 test 상세 엑셀
    test_log_rows = []
    test_result_path = os.path.join(run_save_dir, "test_result.xlsx")

    last_epoch = 0


    for epoch in range(1, num_epochs + 1):
        print(f"\n========== [CLS {target_cls_idx}] Epoch {epoch}/{num_epochs} ==========")
        print(f"[INFO] current epsilon_train: {epsilon_train:.4f}")

        # ✅ train_one_epoch가 p_mod 평균도 반환
        epoch_loss, epoch_reward, epoch_mse, epoch_changed_pix, epoch_pmod = train_one_epoch(
            unet=unet,
            classifier=cnn,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epsilon_train=epsilon_train,
        )

        save_images_flag = (epoch % 100 == 0)

        _, test_loss, test_mean_reward, test_mean_mse, test_mean_changed_pix, test_rows = run_test_once(
            unet,
            cnn,
            test_loader,
            device,
            epsilon_for_test=0.0,
            save_root=test_root,
            epoch=epoch,
            save_images=save_images_flag,
        )

        train_losses.append(epoch_loss)
        test_losses.append(test_loss)
        train_rewards.append(epoch_reward)
        test_rewards.append(test_mean_reward)
        train_changed_pixels.append(epoch_changed_pix)
        test_changed_pixels.append(test_mean_changed_pix)

        # ✅ 그래프: train/test 따로 저장
        plot_metrics_per_epoch_separate(
            result_dir,
            train_losses,
            test_losses,
            train_rewards,
            test_rewards,
            train_changed_pixels,
            test_changed_pixels
        )

        # ============================
        # ✅ (요청) Train 에폭 평균 엑셀 저장
        # ============================
        train_epoch_rows.append({
            "epoch": int(epoch),
            "loss_mean": float(epoch_loss),
            "pixels_changed_mean": float(epoch_changed_pix),
            "modified_prob_mean": float(epoch_pmod),     # ✅ 캡 적용된 p_mod 평균
            "reward_mean": float(epoch_reward),
        })
        df_train_epoch = pd.DataFrame(
            train_epoch_rows,
            columns=["epoch", "loss_mean", "pixels_changed_mean", "modified_prob_mean", "reward_mean"]
        )
        df_train_epoch.to_excel(train_epoch_path, index=False)
        print(f"[SAVE] Updated train_epoch_result.xlsx at: {train_epoch_path}")

        # ============================
        # 기존: Test 상세 엑셀(이미지 단위)
        # ============================
        test_log_rows.extend(test_rows)
        df_test = pd.DataFrame(
            test_log_rows,
            columns=[
                "epoch",
                "image",
                "loss",
                "pixels_changed",
                "original_prob",
                "modified_prob",
                "reward_change",
            ],
        )
        df_test.to_excel(test_result_path, index=False)
        print(f"[SAVE] Updated test_result.xlsx at: {test_result_path}")

        if epoch % 100 == 0:
            ckpt_path_epoch = os.path.join(weight_dir, f"unet_epoch{epoch:04d}.pth")
            torch.save({
                "epoch": epoch,
                "target_cls_idx": target_cls_idx,
                "unet_state_dict": unet.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_loss": best_loss,
                "epsilon_train": epsilon_train,
            }, ckpt_path_epoch)
            print(f"[SAVE] Saved checkpoint (every 100 epochs): {ckpt_path_epoch}")

        if test_loss < best_loss:
            print(
                f"[INFO] Test loss improved: {best_loss:.4f} -> {test_loss:.4f}. "
                f"Decay epsilon_train: {epsilon_train:.4f} -> {epsilon_train * 0.97:.4f}"
            )
            best_loss = test_loss
            best_epoch = epoch

            # ✅ test_loss 기준 best weight 저장
            torch.save({
                "epoch": epoch,
                "target_cls_idx": target_cls_idx,
                "unet_state_dict": unet.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_loss": best_loss,
                "epsilon_train": epsilon_train,
            }, best_ckpt_path)
            print(f"[SAVE] Saved BEST checkpoint: {best_ckpt_path} (epoch={best_epoch}, best_loss={best_loss:.6f})")

            epsilon_train = 0
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            epsilon_train = 0.2
            print(f"[INFO] No improvement of test loss for {no_improve_epochs} epoch(s). "
                  f"Revert U-Net weights to previous epoch.")

        last_epoch = epoch

        if no_improve_epochs >= patience:
            print(f"[EARLY STOP] Test loss did not improve for {patience} epochs. Stop training.")
            break


    final_ckpt_path = os.path.join(weight_dir, f"unet_final_epoch{last_epoch:04d}.pth")
    torch.save({
        "epoch": last_epoch,
        "target_cls_idx": target_cls_idx,
        "unet_state_dict": unet.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_loss": best_loss,
        "epsilon_train": epsilon_train,
    }, final_ckpt_path)
    print(f"[SAVE] Saved final model checkpoint: {final_ckpt_path}")

    print(f"[DONE] Finished training for target class {target_cls_idx}.\n")
