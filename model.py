"""
Step 4: Optimised Model for Google ASL Signs
Uses Transformer encoder instead of LSTM — better for this dataset
because Google ASL has ~400 videos/sign so the model can learn
complex attention patterns.

Architecture:
    Input (B, T=64, F=225)
    → Linear projection (225 → 256)
    → Positional encoding
    → Transformer encoder (4 layers, 8 heads)
    → Global average pooling
    → FC(512) → Dropout → FC(250)

Expected accuracy: 70-85% on Google ASL Signs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ─── Positional Encoding ──────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ─── Transformer-based ASL Recognizer ────────────────────────────────────────

class ASLTransformer(nn.Module):
    """
    Transformer encoder for isolated ASL sign recognition.
    Works significantly better than LSTM when data is abundant (400+ samples/class).
    """
    def __init__(
        self,
        input_dim:   int = 225,
        d_model:     int = 256,
        nhead:       int = 8,
        num_layers:  int = 4,
        num_classes: int = 250,
        dropout:     float = 0.3,
        dim_feedforward: int = 512,
    ):
        super().__init__()

        self.input_norm = nn.LayerNorm(input_dim)
        self.proj       = nn.Linear(input_dim, d_model)
        self.pos_enc    = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # Pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x: (B, T, F)
        Returns logits: (B, num_classes)
        """
        x = self.input_norm(x)
        x = self.proj(x)              # (B, T, d_model)
        x = self.pos_enc(x)
        x = self.transformer(x, src_key_padding_mask=mask)
        x = x.mean(dim=1)             # Global average pooling over time
        return self.classifier(x)

    @torch.no_grad()
    def predict_top_k(self, x: torch.Tensor, idx_to_sign: dict, k: int = 5):
        self.eval()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        probs = F.softmax(self.forward(x), dim=-1)[0]
        top_probs, top_idx = torch.topk(probs, k=min(k, len(idx_to_sign)))
        return [(idx_to_sign[i.item()], round(p.item() * 100, 1))
                for p, i in zip(top_probs, top_idx)]


# ─── Also keep LSTM option for CPU users ──────────────────────────────────────

class ASLRecognizer(nn.Module):
    """BiLSTM + Attention — fallback for CPU (faster to train)."""
    def __init__(self, input_dim=225, hidden_dim=256, num_layers=2,
                 num_classes=250, dropout=0.4):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        lstm_out = hidden_dim * 2
        self.attn = nn.Linear(lstm_out, 1)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out, 512),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x   = self.norm(x)
        out, _ = self.lstm(x)
        w   = torch.softmax(self.attn(out).squeeze(-1), dim=-1)
        ctx = (w.unsqueeze(-1) * out).sum(dim=1)
        return self.classifier(ctx)


# ─── Factory ──────────────────────────────────────────────────────────────────

def build_model(num_classes: int, device: str = "cpu",
                use_transformer: bool = True) -> nn.Module:
    if use_transformer:
        model = ASLTransformer(
            input_dim=225, d_model=256, nhead=8,
            num_layers=4, num_classes=num_classes,
            dropout=0.3, dim_feedforward=512,
        )
    else:
        model = ASLRecognizer(
            input_dim=225, hidden_dim=256, num_layers=2,
            num_classes=num_classes, dropout=0.4,
        )
    return model.to(device)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = build_model(num_classes=250, device=device, use_transformer=True)
    print(model)
    print(f"\nParameters: {count_parameters(model):,}")
    x = torch.randn(4, 64, 225).to(device)
    print(f"Output: {model(x).shape}")
