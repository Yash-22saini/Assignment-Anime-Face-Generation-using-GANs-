# Anime Face Generation using DCGAN

A Deep Convolutional Generative Adversarial Network (DCGAN) trained on the
[Kaggle Anime Face Dataset](https://www.kaggle.com/splcher/animefacedataset)
to generate synthetic 64×64 RGB anime faces.

---

## Features

- DCGAN architecture (Generator + Discriminator)
- Generates 64×64 RGB anime faces
- Training visualisation with TensorBoard
- Loss curve tracking for Generator & Discriminator
- Sample image grids saved every epoch
- Evaluation via Fréchet Inception Distance (FID)

---

## Dataset

| Property | Detail |
|----------|--------|
| Source | [Kaggle — Anime Face Dataset](https://www.kaggle.com/splcher/animefacedataset) |
| Size | ~63,000 images |
| Format | JPEG / PNG |

**Preprocessing applied:**
- Resized to 64×64
- Normalised to \[-1, 1\]
- Augmentation: random horizontal flip, colour jitter

---

## Model Architecture

### Generator — z → 64×64 RGB

| Layer | Operation | Output Shape |
|-------|-----------|--------------|
| Input | Noise vector z | (B, 128, 1, 1) |
| 1 | ConvTranspose2d + BN + ReLU | (B, 1024, 4, 4) |
| 2 | ConvTranspose2d + BN + ReLU | (B, 512, 8, 8) |
| 3 | ConvTranspose2d + BN + ReLU | (B, 256, 16, 16) |
| 4 | ConvTranspose2d + BN + ReLU | (B, 128, 32, 32) |
| 5 | ConvTranspose2d + **Tanh** | (B, 3, 64, 64) |

### Discriminator — 64×64 RGB → scalar

| Layer | Operation | Output Shape |
|-------|-----------|--------------|
| Input | Real or fake image | (B, 3, 64, 64) |
| 1 | Conv2d + LeakyReLU(0.2) | (B, 64, 32, 32) |
| 2 | Conv2d + BN + LeakyReLU | (B, 128, 16, 16) |
| 3 | Conv2d + BN + LeakyReLU | (B, 256, 8, 8) |
| 4 | Conv2d + BN + LeakyReLU | (B, 512, 4, 4) |
| 5 | Conv2d + **Sigmoid** | (B, 1, 1, 1) |

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 50 |
| Batch Size | 128 |
| Learning Rate | 0.0002 |
| Optimiser | Adam |
| β₁, β₂ | 0.5, 0.999 |
| Latent Dim | 128 |
| Image Size | 64×64 |
| Label Smoothing | 0.9 (real labels) |
| Device | GPU (Google Colab T4) |

---

## How to Run

```bash
# Install dependencies
pip install torch torchvision matplotlib tensorboard pytorch-fid

# Train the model
python gan_anime_faces.py

# Monitor training
tensorboard --logdir ./runs/gan_anime

# Generate samples from a saved checkpoint
python gan_anime_faces.py --generate_only --resume checkpoints/ckpt_epoch_0050.pt
```

---

## Project Structure

```
anime-gan/
├── gan_anime_faces.py            # Full GAN pipeline
├── README.md
├── google_colab_notebook.ipynb
├── checkpoints/
│   └── ckpt_epoch_XXXX.pt
└── outputs/
    ├── epoch_XXXX.png            # Sample grids per epoch      
----screenshots/
    └── loss_curves.png           # Training loss plot
```

---

## Results

### Generated Samples

Sample grids are saved after every epoch in `outputs/`. Final samples are in `outputs/final_samples.png`.

### Loss Curves

Generator and Discriminator losses were tracked throughout training and saved to `outputs/loss_curves.png`.

### FID Score

| Metric | Value | Notes |
|--------|-------|-------|
| Fréchet Inception Distance (FID) | **334** | Lower is better; evaluated after 50 epochs |

An FID of 334 after 50 epochs on a single Colab T4 is a reasonable baseline. Scores below 50 are
generally considered good quality; reaching that range requires 100+ epochs and a more stable
training regime (see Future Improvements).

---

## Observations

- The model learns basic anime facial structure (eye placement, face shape) within the first 20 epochs
- Generated images show early-stage realism but lack sharpness and fine detail
- The Discriminator converged faster than the Generator, creating a training imbalance that pushed Generator loss higher in later epochs
- Limited training duration (50 epochs under compute constraints) is the primary driver of the high FID score

---

## Challenges

| Challenge | Impact |
|-----------|--------|
| GAN training instability | Loss oscillation in early epochs |
| Discriminator–Generator imbalance | Generator struggled to keep pace with a strong Discriminator |
| Compute and time constraints | Capped at 50 epochs on Colab free tier |
| High FID score | Reflects limited training; more epochs would improve this significantly |

---

## Future Improvements

- Train for **100–200 epochs** to allow the Generator to fully converge
- Switch to **WGAN-GP** (Wasserstein GAN with Gradient Penalty) for more stable training and a meaningful loss metric
- Explore **StyleGAN2** for higher-resolution, higher-fidelity outputs
- Apply stronger data augmentation (random crop, rotation)
- Add a learning rate scheduler (e.g. cosine annealing)
- Tune the Generator-to-Discriminator update ratio (e.g. 2 G steps per D step)

---

## Key Learnings

- Practical understanding of GAN minimax training dynamics
- Importance of balancing Generator and Discriminator capacity and update frequency
- How label smoothing and weight initialisation affect training stability
- Interpreting FID as a combined measure of image quality and diversity
- Handling a large-scale image dataset efficiently with `DataLoader` and GPU pinned memory

---

## References

- Radford, A., Metz, L., & Chintala, S. (2016). *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.* ICLR 2016.
- Goodfellow, I. et al. (2014). *Generative Adversarial Nets.* NeurIPS 2014.
- [Anime Face Dataset — Kaggle](https://www.kaggle.com/splcher/animefacedataset)
- [PyTorch Documentation](https://pytorch.org/docs/)