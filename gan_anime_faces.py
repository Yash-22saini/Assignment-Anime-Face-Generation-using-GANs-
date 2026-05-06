"""
gan_anime_faces.py
==================
Anime Face Generation using Deep Convolutional GAN (DCGAN)
Dataset: https://www.kaggle.com/splcher/animefacedataset
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image, make_grid
from torch.utils.tensorboard import SummaryWriter

# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────

class Config:
    # Paths
    DATA_DIR        = "./anime_faces"          # Root folder containing images
    OUTPUT_DIR      = "./outputs"
    CHECKPOINT_DIR  = "./checkpoints"
    LOG_DIR         = "./runs/gan_anime"

    # Image settings
    IMAGE_SIZE      = 64                       # Resize all images to 64×64
    CHANNELS        = 3                        # RGB

    # Model hyperparameters
    LATENT_DIM      = 128                      # Size of noise vector z
    GEN_FEATURES    = 64                       # Base feature maps – Generator
    DIS_FEATURES    = 64                       # Base feature maps – Discriminator

    # Training hyperparameters
    EPOCHS          = 100
    BATCH_SIZE      = 128
    LR_G            = 0.0002                   # Generator learning rate
    LR_D            = 0.0002                   # Discriminator learning rate
    BETA1           = 0.5                      # Adam β1
    BETA2           = 0.999                    # Adam β2

    # Label smoothing (helps training stability)
    REAL_LABEL      = 0.9
    FAKE_LABEL      = 0.0

    # Logging / saving
    SAVE_EVERY      = 10                       # Save checkpoint every N epochs
    SAMPLE_EVERY    = 1                        # Save sample grid every N epochs
    FIXED_NOISE_SIZE = 64                      # Number of fixed samples to track

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


cfg = Config()
os.makedirs(cfg.OUTPUT_DIR,     exist_ok=True)
os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 2. DATA PREPARATION
# ─────────────────────────────────────────────

def get_dataloader(data_dir: str, image_size: int, batch_size: int) -> DataLoader:
    """
    Load anime face images from *data_dir* with augmentation and normalisation.

    Expected directory layout (standard torchvision ImageFolder):
        data_dir/
            images/          ← all .jpg / .png files live here
    OR flat layout (all images directly inside data_dir).

    We handle both by wrapping the path in an ImageFolder-compatible structure
    at runtime if necessary.
    """
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),          # mild augmentation
        transforms.ColorJitter(brightness=0.1,
                               contrast=0.1,
                               saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5],       # → [-1, 1]
                             std =[0.5, 0.5, 0.5]),
    ])

    dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    loader  = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    print(f"[Data] {len(dataset):,} images | {len(loader):,} batches per epoch")
    return loader


# ─────────────────────────────────────────────
# 3. MODEL ARCHITECTURE
# ─────────────────────────────────────────────

def _weights_init(m):
    """Custom weight initialisation (DCGAN paper recommendation)."""
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class Generator(nn.Module):
    """
    DCGAN Generator: z → 64×64 RGB image.

    Architecture (transposed convolutions):
        z (128) → 4×4 → 8×8 → 16×16 → 32×32 → 64×64
    """
    def __init__(self, latent_dim: int, features: int, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            # Block 1 – project & reshape: latent_dim → features*8 × 4 × 4
            self._block(latent_dim,     features * 16, 4, 1, 0),   # 4×4
            self._block(features * 16, features * 8,  4, 2, 1),   # 8×8
            self._block(features * 8,  features * 4,  4, 2, 1),   # 16×16
            self._block(features * 4,  features * 2,  4, 2, 1),   # 32×32
            # Final layer – no BatchNorm, Tanh activation
            nn.ConvTranspose2d(features * 2, channels, 4, 2, 1, bias=False),  # 64×64
            nn.Tanh(),
        )
        self.apply(_weights_init)

    @staticmethod
    def _block(in_ch, out_ch, kernel, stride, padding):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, z):
        # z shape: (B, latent_dim, 1, 1)
        return self.net(z)


class Discriminator(nn.Module):
    """
    DCGAN Discriminator: 64×64 RGB image → scalar (real / fake).

    Architecture (strided convolutions):
        64×64 → 32×32 → 16×16 → 8×8 → 4×4 → 1×1
    """
    def __init__(self, features: int, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            # First layer – no BatchNorm
            nn.Conv2d(channels,     features,     4, 2, 1, bias=False),   # 32×32
            nn.LeakyReLU(0.2, inplace=True),

            self._block(features,     features * 2, 4, 2, 1),              # 16×16
            self._block(features * 2, features * 4, 4, 2, 1),              # 8×8
            self._block(features * 4, features * 8, 4, 2, 1),              # 4×4

            # Output – single logit
            nn.Conv2d(features * 8, 1, 4, 1, 0, bias=False),              # 1×1
            nn.Sigmoid(),
        )
        self.apply(_weights_init)

    @staticmethod
    def _block(in_ch, out_ch, kernel, stride, padding):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.net(x).view(-1)


# ─────────────────────────────────────────────
# 4. TRAINING LOOP
# ─────────────────────────────────────────────

def train(cfg: Config):
    device = torch.device(cfg.DEVICE)
    print(f"[Device] Using: {device}")

    # --- Data ---
    loader = get_dataloader(cfg.DATA_DIR, cfg.IMAGE_SIZE, cfg.BATCH_SIZE)

    # --- Models ---
    G = Generator(cfg.LATENT_DIM, cfg.GEN_FEATURES, cfg.CHANNELS).to(device)
    D = Discriminator(cfg.DIS_FEATURES, cfg.CHANNELS).to(device)
    print(f"[Generator]     {sum(p.numel() for p in G.parameters()):,} parameters")
    print(f"[Discriminator] {sum(p.numel() for p in D.parameters()):,} parameters")

    # --- Loss & optimisers ---
    criterion = nn.BCELoss()
    opt_G = optim.Adam(G.parameters(), lr=cfg.LR_G, betas=(cfg.BETA1, cfg.BETA2))
    opt_D = optim.Adam(D.parameters(), lr=cfg.LR_D, betas=(cfg.BETA1, cfg.BETA2))

    # Fixed noise for consistent visualisation across epochs
    fixed_noise = torch.randn(cfg.FIXED_NOISE_SIZE, cfg.LATENT_DIM, 1, 1, device=device)

    # TensorBoard writer
    writer = SummaryWriter(cfg.LOG_DIR)

    history = {"loss_G": [], "loss_D": [], "D_x": [], "D_G_z": []}
    global_step = 0

    for epoch in range(1, cfg.EPOCHS + 1):
        G.train(); D.train()
        epoch_lossG = epoch_lossD = 0.0
        t0 = time.time()

        for batch_idx, (real_imgs, _) in enumerate(loader):
            real_imgs = real_imgs.to(device)
            b = real_imgs.size(0)

            real_labels = torch.full((b,), cfg.REAL_LABEL, device=device)
            fake_labels = torch.full((b,), cfg.FAKE_LABEL,  device=device)

            # ── Train Discriminator ──────────────────────────
            D.zero_grad()

            # Real images
            out_real = D(real_imgs)
            loss_D_real = criterion(out_real, real_labels)
            D_x = out_real.mean().item()

            # Fake images
            noise = torch.randn(b, cfg.LATENT_DIM, 1, 1, device=device)
            fake_imgs = G(noise)
            out_fake = D(fake_imgs.detach())
            loss_D_fake = criterion(out_fake, fake_labels)

            loss_D = loss_D_real + loss_D_fake
            loss_D.backward()
            opt_D.step()

            # ── Train Generator ──────────────────────────────
            G.zero_grad()

            # Generator wants D to classify fakes as real
            out_fake2 = D(fake_imgs)
            loss_G = criterion(out_fake2, real_labels)
            loss_G.backward()
            opt_G.step()

            D_G_z = out_fake2.mean().item()
            epoch_lossD += loss_D.item()
            epoch_lossG += loss_G.item()

            # TensorBoard – per step
            writer.add_scalar("Loss/Discriminator", loss_D.item(), global_step)
            writer.add_scalar("Loss/Generator",     loss_G.item(), global_step)
            writer.add_scalar("Score/D(x)",         D_x,           global_step)
            writer.add_scalar("Score/D(G(z))",      D_G_z,         global_step)
            global_step += 1

        # ── End of epoch bookkeeping ─────────────────────────
        n = len(loader)
        avg_lossD = epoch_lossD / n
        avg_lossG = epoch_lossG / n
        history["loss_D"].append(avg_lossD)
        history["loss_G"].append(avg_lossG)

        elapsed = time.time() - t0
        print(f"Epoch [{epoch:>3}/{cfg.EPOCHS}] "
              f"Loss_D: {avg_lossD:.4f}  Loss_G: {avg_lossG:.4f}  "
              f"D(x): {D_x:.3f}  D(G(z)): {D_G_z:.3f}  "
              f"({elapsed:.1f}s)")

        # ── Save sample images ───────────────────────────────
        if epoch % cfg.SAMPLE_EVERY == 0:
            G.eval()
            with torch.no_grad():
                fake_sample = G(fixed_noise)
            grid = make_grid(fake_sample, nrow=8, normalize=True, value_range=(-1, 1))
            save_image(grid, f"{cfg.OUTPUT_DIR}/epoch_{epoch:04d}.png")
            writer.add_image("Generated", grid, epoch)
            G.train()

        # ── Save checkpoint ──────────────────────────────────
        if epoch % cfg.SAVE_EVERY == 0:
            torch.save({
                "epoch": epoch,
                "G_state": G.state_dict(),
                "D_state": D.state_dict(),
                "opt_G":   opt_G.state_dict(),
                "opt_D":   opt_D.state_dict(),
            }, f"{cfg.CHECKPOINT_DIR}/ckpt_epoch_{epoch:04d}.pt")

    writer.close()
    plot_loss_curves(history, cfg.OUTPUT_DIR)
    return G, D, history


# ─────────────────────────────────────────────
# 5. EVALUATION UTILITIES
# ─────────────────────────────────────────────

def plot_loss_curves(history: dict, output_dir: str):
    """Plot and save generator / discriminator loss curves."""
    epochs = range(1, len(history["loss_G"]) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["loss_G"], label="Generator Loss",     color="royalblue")
    plt.plot(epochs, history["loss_D"], label="Discriminator Loss", color="tomato")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title("GAN Training Loss Curves"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/loss_curves.png", dpi=150)
    plt.close()
    print(f"[Eval] Loss curves saved → {output_dir}/loss_curves.png")


def generate_samples(G: nn.Module, num_samples: int, latent_dim: int,
                     device: str, output_dir: str, filename: str = "final_samples.png"):
    """Generate a grid of images from a trained Generator."""
    G.eval()
    noise = torch.randn(num_samples, latent_dim, 1, 1, device=device)
    with torch.no_grad():
        imgs = G(noise)
    grid = make_grid(imgs, nrow=int(num_samples ** 0.5),
                     normalize=True, value_range=(-1, 1))
    save_image(grid, f"{output_dir}/{filename}")
    print(f"[Eval] Sample grid saved → {output_dir}/{filename}")


def compute_fid_placeholder():
    """
    Placeholder for Fréchet Inception Distance (FID) computation.

    Real FID requires the 'pytorch-fid' package:
        pip install pytorch-fid

    Usage (after training):
        python -m pytorch_fid path/to/real_images path/to/generated_images

    Lower FID = better quality + diversity. State-of-the-art GANs on anime
    faces typically achieve FID < 20.
    """
    print("[Eval] Install pytorch-fid and run:")
    print("       python -m pytorch_fid <real_dir> <generated_dir>")


def compute_inception_score_placeholder():
    """
    Placeholder for Inception Score (IS) computation.

    Real IS requires the 'torch-inception-score' package or a custom
    implementation using torchvision's Inception v3.

    Higher IS = better quality + diversity.
    """
    print("[Eval] Inception Score: use torchvision Inception v3 on generated images.")


# ─────────────────────────────────────────────
# 6. RESUME FROM CHECKPOINT
# ─────────────────────────────────────────────

def load_checkpoint(path: str, G: nn.Module, D: nn.Module,
                    opt_G, opt_D, device: str):
    """Resume training from a saved checkpoint."""
    ckpt = torch.load(path, map_location=device)
    G.load_state_dict(ckpt["G_state"])
    D.load_state_dict(ckpt["D_state"])
    opt_G.load_state_dict(ckpt["opt_G"])
    opt_D.load_state_dict(ckpt["opt_D"])
    print(f"[Checkpoint] Resumed from epoch {ckpt['epoch']}")
    return ckpt["epoch"]


# ─────────────────────────────────────────────
# 7. ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Anime Face GAN Training")
    parser.add_argument("--data_dir",    type=str, default=cfg.DATA_DIR,
                        help="Root directory of the Anime Face Dataset")
    parser.add_argument("--epochs",      type=int, default=cfg.EPOCHS)
    parser.add_argument("--batch_size",  type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--latent_dim",  type=int, default=cfg.LATENT_DIM)
    parser.add_argument("--lr",          type=float, default=cfg.LR_G)
    parser.add_argument("--resume",      type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--generate_only", action="store_true",
                        help="Skip training; only generate samples from a checkpoint")
    args = parser.parse_args()

    # Override config with CLI args
    cfg.DATA_DIR   = args.data_dir
    cfg.EPOCHS     = args.epochs
    cfg.BATCH_SIZE = args.batch_size
    cfg.LATENT_DIM = args.latent_dim
    cfg.LR_G = cfg.LR_D = args.lr

    device = torch.device(cfg.DEVICE)

    if args.generate_only:
        assert args.resume, "--resume is required with --generate_only"
        G = Generator(cfg.LATENT_DIM, cfg.GEN_FEATURES, cfg.CHANNELS).to(device)
        D = Discriminator(cfg.DIS_FEATURES, cfg.CHANNELS).to(device)
        opt_G = optim.Adam(G.parameters())
        opt_D = optim.Adam(D.parameters())
        load_checkpoint(args.resume, G, D, opt_G, opt_D, cfg.DEVICE)
        generate_samples(G, 64, cfg.LATENT_DIM, cfg.DEVICE,
                         cfg.OUTPUT_DIR, "generated_grid.png")
    else:
        G, D, history = train(cfg)
        generate_samples(G, 64, cfg.LATENT_DIM, cfg.DEVICE, cfg.OUTPUT_DIR)
        compute_fid_placeholder()
        compute_inception_score_placeholder()
