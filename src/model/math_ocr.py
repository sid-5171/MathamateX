import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(x + out)


class VisionEncoder(nn.Module):
    """
    Lightweight 8x downsampling CNN:
      Input:  (B, 1, 160, 640)
      Output: (B, 256, 20, 80)
    """
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ResBlock(64, kernel_size=3),
            ResBlock(64, kernel_size=5),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            ResBlock(128, kernel_size=3),
            ResBlock(128, kernel_size=5),
            ResBlock(128, kernel_size=3),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(128, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.stage3 = nn.Sequential(
            ResBlock(d_model, kernel_size=3),
            ResBlock(d_model, kernel_size=3),
            ResBlock(d_model, kernel_size=3),
            ResBlock(d_model, kernel_size=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(self.stem(x))
        x = self.stage2(self.down2(x))
        x = self.stage3(self.down3(x))
        return x


def build_2d_sinusoidal_pos_encoding(height: int, width: int, d_model: int) -> torch.Tensor:
    assert d_model % 4 == 0, "d_model must be divisible by 4"
    half_d = d_model // 2
    div_term = torch.exp(
        torch.arange(0, half_d, 2, dtype=torch.float32) * (-math.log(10000.0) / half_d)
    )

    y_pos = torch.arange(height, dtype=torch.float32).unsqueeze(1)
    x_pos = torch.arange(width, dtype=torch.float32).unsqueeze(1)

    pe_y = torch.zeros(height, half_d)
    pe_y[:, 0::2] = torch.sin(y_pos * div_term)
    pe_y[:, 1::2] = torch.cos(y_pos * div_term)

    pe_x = torch.zeros(width, half_d)
    pe_x[:, 0::2] = torch.sin(x_pos * div_term)
    pe_x[:, 1::2] = torch.cos(x_pos * div_term)

    pe_y = pe_y.unsqueeze(1).expand(height, width, half_d)
    pe_x = pe_x.unsqueeze(0).expand(height, width, half_d)
    pe = torch.cat([pe_y, pe_x], dim=-1)
    return pe.permute(2, 0, 1).unsqueeze(0)


class MathRecognizer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 128,
        pad_id: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

        self.encoder = VisionEncoder(d_model=d_model)
        self.register_buffer(
            "pos_2d",
            build_2d_sinusoidal_pos_encoding(20, 80, d_model),
            persistent=False,
        )

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.seq_pos_emb = nn.Embedding(max_seq_len, d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers,norm=nn.LayerNorm(d_model))
        self.out_proj = nn.Linear(d_model, vocab_size)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(images)
        feat = feat + self.pos_2d
        return feat.flatten(2).transpose(1, 2)  # (B, 1600, 256)

    def decode_tokens(self, memory: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        b, t = tgt_ids.shape
        positions = torch.arange(t, device=tgt_ids.device).unsqueeze(0)
        tgt = self.tok_emb(tgt_ids) + self.seq_pos_emb(positions)

        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            t, device=tgt_ids.device, dtype=torch.float32
        )
        # Use float mask (-inf on pad) to match causal_mask dtype cleanly
        tgt_key_padding_mask = torch.zeros(
            (b, t), device=tgt_ids.device, dtype=torch.float32
        ).masked_fill(tgt_ids == self.pad_id, float("-inf"))

        out = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return self.out_proj(out)

    def forward(self, images: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        memory = self.encode_image(images)
        return self.decode_tokens(memory, tgt_ids)

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        sos_id: int,
        eos_id: int,
        brace_open_id: int,
        brace_close_id: int,
        left_delim_ids: tuple[int, ...] = (),
        right_delim_ids: tuple[int, ...] = (),
        max_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Greedy autoregressive decoding with brace & \\left/\\right balance masking."""
        self.eval()
        max_steps = min(max_len or self.max_seq_len, self.max_seq_len)
        b = images.size(0)
        device = images.device

        memory = self.encode_image(images)
        seq = torch.full((b, 1), sos_id, dtype=torch.long, device=device)
        probs_out = []

        brace_depth = torch.zeros(b, dtype=torch.long, device=device)
        lr_depth = torch.zeros(b, dtype=torch.long, device=device)
        finished = torch.zeros(b, dtype=torch.bool, device=device)

        for _ in range(max_steps - 1):
            logits = self.decode_tokens(memory, seq)[:, -1, :]

            for i in range(b):
                if brace_depth[i] > 0 or lr_depth[i] > 0:
                    logits[i, eos_id] = -1e9
                if brace_depth[i] == 0:
                    logits[i, brace_close_id] = -1e9
                if lr_depth[i] == 0:
                    for rid in right_delim_ids:
                        logits[i, rid] = -1e9

            step_probs = F.softmax(logits, dim=-1)
            next_prob, next_id = step_probs.max(dim=-1)

            brace_depth += (next_id == brace_open_id).long()
            brace_depth = torch.clamp(brace_depth - (next_id == brace_close_id).long(), min=0)
            for lid in left_delim_ids:
                lr_depth += (next_id == lid).long()
            for rid in right_delim_ids:
                lr_depth = torch.clamp(lr_depth - (next_id == rid).long(), min=0)

            next_id = torch.where(finished, torch.full_like(next_id, eos_id), next_id)
            finished = finished | (next_id == eos_id)

            seq = torch.cat([seq, next_id.unsqueeze(1)], dim=1)
            probs_out.append(next_prob.unsqueeze(1))

            if finished.all():
                break

        probs_tensor = (
            torch.cat(probs_out, dim=1) if probs_out else torch.empty((b, 0), device=device)
        )
        return seq, probs_tensor


if __name__ == "__main__":
    model = MathRecognizer(vocab_size=236)
    total_params = sum(p.numel() for p in model.parameters())
    x = torch.randn(2, 1, 160, 640)
    tgt = torch.randint(0, 236, (2, 16))
    logits = model(x, tgt)
    print(f"Total parameters: {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"Logits shape: {tuple(logits.shape)}")