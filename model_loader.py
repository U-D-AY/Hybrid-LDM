"""
Load exported checkpoint and run text-to-chest-X-ray generation.
Model architectures must match the training notebook exactly.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from diffusers import DDPMScheduler

# Optional PennyLane for quantum model
try:
    import pennylane as qml
    pennylane_available = True
except Exception:
    qml = None
    pennylane_available = False


# ---------------------------------------------------------------------------
# Model definitions (must match notebook)
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.net(x))


class Encoder(nn.Module):
    def __init__(self, in_ch=1, base_ch=64, latent_ch=8):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_ch), nn.ReLU(inplace=True), ResBlock(base_ch),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_ch * 2), nn.ReLU(inplace=True), ResBlock(base_ch * 2),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_ch * 4), nn.ReLU(inplace=True), ResBlock(base_ch * 4),
        )
        self.conv_mu = nn.Conv2d(base_ch * 4, latent_ch, 1)
        self.conv_logvar = nn.Conv2d(base_ch * 4, latent_ch, 1)

    def forward(self, x):
        h1 = self.enc1(x)
        h2 = self.enc2(h1)
        h3 = self.enc3(h2)
        return self.conv_mu(h3), self.conv_logvar(h3)


class Decoder(nn.Module):
    def __init__(self, out_ch=1, base_ch=64, latent_ch=8):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv2d(latent_ch, base_ch * 4, 3, padding=1),
            nn.GroupNorm(8, base_ch * 4), nn.ReLU(inplace=True), ResBlock(base_ch * 4),
        )
        self.up1 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 4, stride=2, padding=1)
        self.dec1 = nn.Sequential(nn.GroupNorm(8, base_ch * 2), nn.ReLU(inplace=True), ResBlock(base_ch * 2))
        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch, 4, stride=2, padding=1)
        self.dec2 = nn.Sequential(nn.GroupNorm(8, base_ch), nn.ReLU(inplace=True), ResBlock(base_ch))
        self.up3 = nn.ConvTranspose2d(base_ch, base_ch // 2, 4, stride=2, padding=1)
        self.dec3 = nn.Sequential(
            nn.GroupNorm(8, base_ch // 2), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch // 2, out_ch, 3, padding=1)
        )

    def forward(self, z):
        h = self.in_conv(z)
        h = self.up1(h)
        h = self.dec1(h)
        h = self.up2(h)
        h = self.dec2(h)
        h = self.up3(h)
        return self.dec3(h)


class VAE(nn.Module):
    def __init__(self, in_ch=1, base_ch=64, latent_ch=8):
        super().__init__()
        self.encoder = Encoder(in_ch, base_ch, latent_ch)
        self.decoder = Decoder(in_ch, base_ch, latent_ch)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        z = mu + eps * std
        return self.decode(z), mu, logvar, z


class TinyTextEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=256, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.hidden_dim = hidden_dim

    def forward(self, input_ids):
        emb = self.embedding(input_ids)
        _, h_n = self.gru(emb)
        return h_n.squeeze(0)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps):
        half_dim = self.dim // 2
        timesteps = timesteps.float()
        freqs = torch.exp(
            torch.arange(half_dim, device=timesteps.device).float() *
            (-math.log(10000.0) / max(1, (half_dim - 1)))
        )
        args = timesteps[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )

    def forward(self, x):
        x_attn, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + x_attn
        x = x + self.mlp(self.norm2(x))
        return x


class UViT(nn.Module):
    def __init__(self, in_channels, embed_dim=256, depth=2, num_heads=4, spatial_size=8):
        super().__init__()
        self.proj_in = nn.Conv2d(in_channels, embed_dim, kernel_size=1)
        self.proj_out = nn.Conv2d(embed_dim, in_channels, kernel_size=1)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads) for _ in range(depth)])
        num_tokens = spatial_size * spatial_size
        self.pos = nn.Parameter(torch.randn(1, num_tokens, embed_dim) * 0.02)
        self.spatial_size = spatial_size

    def forward(self, x):
        B, C, H, W = x.shape
        t = self.proj_in(x)
        E = t.shape[1]
        tokens = t.view(B, E, H * W).permute(0, 2, 1)
        tokens = tokens + self.pos
        for blk in self.blocks:
            tokens = blk(tokens)
        out = tokens.permute(0, 2, 1).view(B, E, H, W)
        out = self.proj_out(out)
        return x + out


class ClassicalResidualBlock(nn.Module):
    def __init__(self, channels, hidden=512):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.ReLU()
        )
        self.spatial_head = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1)
        )
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        B, C, H, W = x.shape
        pooled = self.pool(x).view(B, C)
        ch_res = self.mlp(pooled)
        ch_res = ch_res.view(B, C, 1, 1).expand(-1, -1, H, W)
        spat_res = self.spatial_head(ch_res)
        return x + self.alpha * spat_res


class QuantumResidualBlock(nn.Module):
    def __init__(self, channels, n_qubits=6, n_layers=3, hidden=512):
        super().__init__()
        self.channels = channels
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.use_quantum = pennylane_available

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.to_angles = nn.Linear(channels, n_qubits)

        if self.use_quantum:
            try:
                dev = qml.device("lightning.qubit", wires=n_qubits)
            except Exception:
                dev = qml.device("default.qubit", wires=n_qubits)
            self.dev = dev
            self.q_weights = nn.Parameter(0.01 * torch.randn(n_layers, n_qubits, 3))

            @qml.qnode(self.dev, interface="torch")
            def circuit(angles, weights):
                for i in range(n_qubits):
                    qml.RY(angles[i], wires=i)
                qml.templates.StronglyEntanglingLayers(weights, wires=list(range(n_qubits)))
                return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

            self.circuit = circuit
        else:
            self.q_weights = nn.Parameter(torch.zeros(n_layers, n_qubits, 3))
            self.circuit = None

        self.post = nn.Sequential(
            nn.Linear(n_qubits, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.ReLU()
        )
        self.spatial_head = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1)
        )
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        B, C, H, W = x.shape
        pooled = self.pool(x).view(B, C)
        angles = torch.tanh(self.to_angles(pooled)) * (math.pi / 2)

        qouts = []
        for b in range(B):
            if self.use_quantum and self.circuit is not None:
                out = self.circuit(angles[b], self.q_weights)
            else:
                out = torch.tanh(angles[b][:self.n_qubits])
            if isinstance(out, torch.Tensor):
                out_t = out.to(x.device).float()
            else:
                out_t = torch.tensor(out, dtype=torch.float32, device=x.device)
            qouts.append(out_t)
        qouts = torch.stack(qouts, dim=0)
        ch_res = self.post(qouts)
        ch_res = ch_res.view(B, C, 1, 1).expand(-1, -1, H, W)
        spat_res = self.spatial_head(ch_res)
        return x + self.alpha * spat_res


class LatentUNetDenoiser(nn.Module):
    def __init__(self, latent_ch=8, base_ch=64, text_dim=256, n_qubits=6, n_layers=3, hidden=512,
                 use_quantum=False, use_uvit=True, uvit_config=None, img_res=128):
        super().__init__()
        self.latent_ch = latent_ch
        self.base_ch = base_ch

        self.enc_in = nn.Sequential(
            nn.Conv2d(latent_ch, base_ch, 3, padding=1),
            nn.GroupNorm(8, base_ch),
            nn.ReLU(inplace=True),
            ResBlock(base_ch)
        )
        self.down = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_ch * 2),
            nn.ReLU(inplace=True),
            ResBlock(base_ch * 2)
        )
        self.bottleneck = ResBlock(base_ch * 2)

        spatial_size = img_res // 8 // 2
        if use_uvit and uvit_config:
            self.u_vit = UViT(
                in_channels=base_ch * 2,
                embed_dim=uvit_config.get("embed_dim", 256),
                depth=uvit_config.get("depth", 2),
                num_heads=uvit_config.get("num_heads", 4),
                spatial_size=spatial_size
            )
        else:
            self.u_vit = None

        self.time_emb = SinusoidalTimeEmbedding(dim=128)
        self.time_proj = nn.Linear(128, base_ch * 2)
        self.text_proj = nn.Linear(text_dim, base_ch * 2)

        if use_quantum and pennylane_available:
            self.res_block = QuantumResidualBlock(
                channels=base_ch * 2, n_qubits=n_qubits, n_layers=n_layers, hidden=hidden
            )
        else:
            self.res_block = ClassicalResidualBlock(channels=base_ch * 2, hidden=hidden)

        self.up = nn.ConvTranspose2d(base_ch * 2, base_ch, 4, stride=2, padding=1)
        self.dec = nn.Sequential(
            ResBlock(base_ch * 2),
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
            nn.GroupNorm(8, base_ch),
            nn.ReLU(inplace=True),
            ResBlock(base_ch)
        )
        self.out_conv = nn.Conv2d(base_ch, latent_ch, 3, padding=1)

    def forward(self, z_noisy, timesteps, text_emb):
        B, C, H, W = z_noisy.shape
        x1 = self.enc_in(z_noisy)
        x2 = self.down(x1)
        b = self.bottleneck(x2)
        if self.u_vit is not None:
            b = self.u_vit(b)
        t_emb = self.time_emb(timesteps)
        t_feat = self.time_proj(t_emb)
        txt_feat = self.text_proj(text_emb)
        cond = (t_feat + txt_feat).view(B, -1, 1, 1)
        b = b + cond
        b = self.res_block(b)
        u = self.up(b)
        u = torch.cat([u, x1], dim=1)
        d = self.dec(u)
        return self.out_conv(d)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def basic_tokenize(text: str):
    return text.lower().replace("\n", " ").split()


def encode_text(text: str, stoi: dict, max_seq_len: int, pad_id: int, bos_id: int, eos_id: int, unk_id: int):
    toks = basic_tokenize(text)[:max_seq_len - 2]
    ids = [bos_id] + [stoi.get(t, unk_id) for t in toks] + [eos_id]
    if len(ids) < max_seq_len:
        ids += [pad_id] * (max_seq_len - len(ids))
    return ids


# ---------------------------------------------------------------------------
# Load checkpoint and run generation
# ---------------------------------------------------------------------------

def load_config(export_dir: Path) -> dict:
    with open(export_dir / "config.json", "r") as f:
        return json.load(f)


def load_tokenizer(export_dir: Path):
    data = torch.load(export_dir / "tokenizer.pt", map_location="cpu", weights_only=False)
    stoi = data["stoi"]
    itos = data["itos"]
    max_seq_len = int(data["max_seq_len"])
    pad_id = int(data["pad_id"])
    bos_id = int(data["bos_id"])
    eos_id = int(data["eos_id"])
    unk_id = stoi.get("<unk>", 1)

    def encode(prompt: str):
        return encode_text(prompt, stoi, max_seq_len, pad_id, bos_id, eos_id, unk_id)

    return {"encode": encode, "vocab_size": len(itos), "pad_id": pad_id, "max_seq_len": max_seq_len}


def load_pipeline(export_dir: str | Path, device: str = None):
    export_dir = Path(export_dir)
    if not export_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {export_dir}")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)

    cfg = load_config(export_dir)
    tokenizer = load_tokenizer(export_dir)

    # VAE
    vae = VAE(
        in_ch=1,
        base_ch=cfg["BASE_CH"],
        latent_ch=cfg["LATENT_CH"]
    )
    vae.load_state_dict(torch.load(export_dir / "vae.pt", map_location=device, weights_only=True))
    vae = vae.to(device).eval()

    # Text encoder
    text_encoder = TinyTextEncoder(
        vocab_size=tokenizer["vocab_size"],
        embed_dim=256,
        hidden_dim=256,
        pad_id=tokenizer["pad_id"]
    )
    text_encoder.load_state_dict(
        torch.load(export_dir / "text_encoder.pt", map_location=device, weights_only=True)
    )
    text_encoder = text_encoder.to(device).eval()

    uvit_cfg = {
        "embed_dim": cfg["UVIT_EMBED_DIM"],
        "depth": cfg["UVIT_DEPTH"],
        "num_heads": cfg["UVIT_NUM_HEADS"],
    }
    img_res = cfg["IMG_RES"]

    def _load_unet(use_quantum: bool):
        unet = LatentUNetDenoiser(
            latent_ch=cfg["LATENT_CH"],
            base_ch=cfg["BASE_CH"],
            text_dim=256,
            n_qubits=cfg["QUANT_N_QUBITS"],
            n_layers=cfg["QUANT_N_LAYERS"],
            hidden=cfg["QUANT_HIDDEN"],
            use_quantum=use_quantum,
            use_uvit=cfg["USE_UVIT"],
            uvit_config=uvit_cfg,
            img_res=img_res,
        )
        fname = "unet_quantum.pt" if use_quantum else "unet_classical.pt"
        unet.load_state_dict(
            torch.load(export_dir / fname, map_location=device, weights_only=True)
        )
        return unet.to(device).eval()

    unet_classical = _load_unet(use_quantum=False)
    unet_quantum = _load_unet(use_quantum=True)

    scheduler = DDPMScheduler.from_pretrained(export_dir / "scheduler")

    return {
        "device": device,
        "cfg": cfg,
        "tokenizer": tokenizer,
        "vae": vae,
        "text_encoder": text_encoder,
        "unet_classical": unet_classical,
        "unet_quantum": unet_quantum,
        "scheduler": scheduler,
    }


@torch.no_grad()
def generate(
    pipeline: dict,
    prompt: str,
    model_type: str = "classical",
    num_steps: int = 50,
    seed: int = None,
) -> np.ndarray:
    """Generate a 128x128 grayscale chest X-ray image from text. Returns (H, W) numpy array in [0, 1]."""
    device = pipeline["device"]
    cfg = pipeline["cfg"]
    tokenizer = pipeline["tokenizer"]
    vae = pipeline["vae"]
    text_encoder = pipeline["text_encoder"]
    unet = pipeline["unet_classical"] if model_type == "classical" else pipeline["unet_quantum"]
    scheduler = pipeline["scheduler"]

    if seed is not None:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

    input_ids = torch.tensor(
        [tokenizer["encode"](prompt)],
        dtype=torch.long,
        device=device,
    )
    txt_emb = text_encoder(input_ids)

    H_latent = cfg["IMG_RES"] // 8
    W_latent = cfg["IMG_RES"] // 8
    z = torch.randn(1, cfg["LATENT_CH"], H_latent, W_latent, device=device)

    scheduler.set_timesteps(num_steps)
    for t in scheduler.timesteps:
        t_batch = torch.full((1,), int(t.item()), device=device, dtype=torch.long)
        eps = unet(z, t_batch, txt_emb)
        z = scheduler.step(eps, t, z).prev_sample

    x = vae.decode(z)
    x = (x.clamp(-1, 1) + 1.0) / 2.0
    img = x[0, 0].cpu().numpy()
    return img
