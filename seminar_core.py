# Extracted without algorithm changes from curator cells 44,45,48.
# Course commit: c89485bc29ef317637274e4069a842e653220a60
import math
import numpy as np
import torch
from torch import nn
STATE_DIM, ACT_DIM = 10, 6
MAX_TOKENS, PAD_ID, TIME_DIM, TIME_SCALE = 16, 0, 32, 1000.0
BLIND = False
# A VLA reads words, and words must become integers. We build the WHOLE tokenizer
# from scratch: a fixed WORD-LEVEL vocab (no BPE, no HF tokenizers), four special
# ids, pad/truncate to MAX_TOKENS. It is tiny (~40 words) on purpose — a real VLA
# uses a 30k+ subword vocab from a pretrained language model, which is one of the
# things chapter 1.8 reaches for. Here the point is the MECHANISM, laid bare.
_SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]  # ids 0..3, by construction
# --break leak appends one of these compass words per FRAME. They must be IN vocab:
# an out-of-vocab word would collapse to <unk> and leak nothing.
_DIRECTIONS = ["east", "northeast", "north", "northwest",
               "west", "southwest", "south", "southeast"]


class Tokenizer:
    """Word-level tokenizer over a FIXED vocab. Deterministic: the vocab is the
    sorted set of corpus words, so the same corpus always yields the same ids."""

    def __init__(self, corpus: list[str]) -> None:
        words = sorted({w for text in corpus for w in text.split()})
        self.itos = _SPECIALS + words              # index -> string
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> np.ndarray:
        # [BOS] word ids... [EOS], unknown words -> <unk>, then pad/truncate.
        ids = [self.stoi["<bos>"]]
        ids += [self.stoi.get(w, self.stoi["<unk>"]) for w in text.split()]
        ids.append(self.stoi["<eos>"])
        ids = ids[:MAX_TOKENS] + [self.stoi["<pad>"]] * (MAX_TOKENS - len(ids))
        return np.asarray(ids[:MAX_TOKENS], dtype=np.int64)


def direction_word(action_xy: np.ndarray) -> str:
    """8-way compass word for a 2D action vector; the leak template appends it."""
    sector = int(np.round(np.arctan2(action_xy[1], action_xy[0]) / (np.pi / 4))) % 8
    return _DIRECTIONS[sector]

class VisionEncoder(nn.Module):
    # Small CNN initialized from scratch; the sighted run trains these weights.
    def __init__(self, width, feature_dim):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(2 * width, 4 * width, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(4 * width, feature_dim)

    def forward(self, images_uint8):
        x = images_uint8.to(torch.float32).permute(0, 3, 1, 2) / 127.5 - 1.0
        return self.head(self.stem(x).flatten(1))

@torch.no_grad()
def encode_frames(vision_model, frames, device, batch=256):
    features = []
    for start in range(0, len(frames), batch):
        images = torch.from_numpy(frames[start:start+batch]).to(device)
        features.append(vision_model(images).cpu().numpy())
    return np.concatenate(features).astype(np.float32)

def encode_instruction(text):
    return tokenizer.encode(text)

# The tiny VLM + flow head, from scratch. No transformers, no einops — a transformer
# block is a from-scratch multi-head attention (Q,K,V projections, a scaled dot-product
# softmax, an output projection) plus an MLP, with pre-norm residuals. That is the whole
# "backbone"; the lesson is the FUSION, not a big architecture.
def sinusoidal_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Continuous flow time (B,) -> (B, dim) sinusoidal features (ch1.5 / ch1.4)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    ang = t.float()[:, None] * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], dim=1)


class Block(nn.Module):
    """One pre-norm transformer block: self-attention that lets vision, state, and each
    word token exchange information, then a per-token MLP. Built from nn.Linear only."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.last_attn = None  # CLS-token attention over the sequence, for the rerun viz

    def forward(self, x: torch.Tensor, key_pad: torch.Tensor) -> torch.Tensor:
        B, L, dim = x.shape
        h, hd = self.heads, dim // self.heads
        qkv = self.qkv(self.ln1(x)).reshape(B, L, 3, h, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                      # each (B, h, L, hd)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)   # (B, h, L, L)
        scores = scores.masked_fill(key_pad[:, None, None, :], float("-inf"))  # ignore <pad> keys
        attn = scores.softmax(dim=-1)
        self.last_attn = attn[:, :, 0, :].mean(1).detach()   # (B, L): how CLS attends to each input
        x = x + self.proj((attn @ v).transpose(1, 2).reshape(B, L, dim))
        return x + self.mlp(self.ln2(x))


class TinyVLA(nn.Module):
    """Fuse instruction + vision + state -> one conditioning vector, then predict the
    flow velocity of the action conditioned on it. The sequence is
    [CLS, vision, state, tok_0..tok_15]; the CLS output (after the blocks) is the fused
    representation the flow head sees. blind=True zeros the vision input (Break It)."""

    def __init__(self, vocab_size: int, feat_dim: int, dim: int, layers: int, heads: int,
                 hidden: int, stats: dict) -> None:
        super().__init__()
        self.blind = BLIND
        self.tok_embed = nn.Embedding(vocab_size, dim, padding_idx=PAD_ID)
        self.vision_proj = nn.Linear(feat_dim, dim)
        self.state_proj = nn.Linear(STATE_DIM, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(0.02 * torch.randn(1, 3 + MAX_TOKENS, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.vel = nn.Sequential(
            nn.Linear(ACT_DIM + TIME_DIM + dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, ACT_DIM),
        )
        for name, value in stats.items():
            self.register_buffer(name, torch.from_numpy(value))

    def fuse(self, tokens: torch.Tensor, img_feat: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        B = tokens.shape[0]
        feat = (img_feat - self.feat_mean) / self.feat_std
        if self.blind:  # Break It: the policy gets NO vision — must solve from words + state
            feat = torch.zeros_like(feat)
        st = (2.0 * (state - self.state_min) / self.state_range - 1.0).clamp(-1.0, 1.0)
        seq = torch.cat([
            self.cls.expand(B, -1, -1),        # a learned query that reads out the fusion
            self.vision_proj(feat)[:, None],   # the frozen image feature, as one token
            self.state_proj(st)[:, None],      # the state, as one token
            self.tok_embed(tokens),            # the instruction, one token per word id
        ], dim=1) + self.pos
        key_pad = torch.zeros(B, 3 + MAX_TOKENS, dtype=torch.bool, device=tokens.device)
        key_pad[:, 3:] = tokens == PAD_ID      # attention ignores padded instruction slots
        for blk in self.blocks:
            seq = blk(seq, key_pad)
        return self.norm(seq[:, 0])            # the CLS row: the fused conditioning vector

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.vel(torch.cat([x_t, sinusoidal_embed(t * TIME_SCALE, TIME_DIM), cond], dim=1))


def flow_loss(model: TinyVLA, x0: torch.Tensor, mask: torch.Tensor,
              tokens: torch.Tensor, img: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """ch1.5's conditional flow-matching loss, now conditioned on the fused VLM vector
    and MASKED to each embodiment's real action dims (pusht's padded 2:6 never train)."""
    t = torch.rand(len(x0), generator=gen).to(device)
    noise = torch.randn(x0.shape, generator=gen).to(device)
    x_t = (1.0 - t)[:, None] * noise + t[:, None] * x0
    target_v = x0 - noise                                     # velocity of the straight noise->data line
    pred = model.velocity(x_t, t, model.fuse(tokens, img, state))
    # Average the velocity MSE over each example's VALID dims, THEN over examples, so a
    # 2-D PushT frame and a 6-D ALOHA frame weigh the same. Summing instead lets the
    # higher-DOF embodiment dominate the gradient and starve the other task (measured).
    return ((((pred - target_v) ** 2) * mask).sum(1) / mask.sum(1)).mean()


@torch.no_grad()
def sample_action(model: TinyVLA, cond: torch.Tensor, steps: int) -> torch.Tensor:
    """Sample by integrating the velocity ODE from noise (ch1.5), in standardized space."""
    x = torch.randn((cond.shape[0], ACT_DIM), generator=gen).to(device)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((cond.shape[0],), i * dt, device=device)
        x = x + dt * model.velocity(x, t, cond)              # forward Euler along the field
    return x