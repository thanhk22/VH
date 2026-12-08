"""Binary FSA-CNN architecture from VITAL HORIZON."""
import torch
from torch import nn
HIDDEN_DIM = 192
class FSABlock(nn.Module):
    """
    Feature Self-Attention Block:
    - Channel attention: squeeze-excite dọc temporal axis
    - Temporal attention: conv1d dọc channel axis
    """
    def __init__(self, channels: int, reduction: int = 4, temporal_kernel: int = 7):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, channels), nn.LayerNorm(channels),
        )
        self.temporal_conv = nn.Conv1d(
            1, 1, kernel_size=temporal_kernel,
            padding=temporal_kernel // 2, bias=False
        )
        self.norm = nn.BatchNorm1d(channels, momentum=0.01)

    def forward(self, x):
        # x: [B, C, T]
        b, c, t = x.shape
        ca = torch.sigmoid(self.channel_mlp(x.mean(dim=2))).unsqueeze(-1)   # [B, C, 1]
        ta = torch.sigmoid(self.temporal_conv(x.mean(dim=1, keepdim=True)))  # [B, 1, T]
        return self.norm(x * ca * ta)


class ResidualFSABlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4,
                 temporal_kernel: int = 7, dropout: float = 0.15):
        super().__init__()
        self.fsa  = FSABlock(channels, reduction, temporal_kernel)
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn   = nn.BatchNorm1d(channels, momentum=0.01)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.fsa(x)
        out = self.relu(self.bn(self.conv(out)))
        return self.relu(self.drop(out) + x)


# ─────────────────────────────────────────────────────────────
# FSACNN — Main Model
# ─────────────────────────────────────────────────────────────

class FSACNN(nn.Module):
    """
    Temporal CNN với FSA attention và Global Avg+Max pooling.

    Args:
        input_dim  : 277 đặc trưng từ bộ tiền xử lý gốc
        num_classes: 2 (Normal, Abnormal)
        hidden_dim : 192 (phải khớp với lúc train)
        dropout    : 0.40
    """
    def __init__(self, input_dim: int, num_classes: int,
                 hidden_dim: int = HIDDEN_DIM, dropout: float = 0.40):
        super().__init__()
        hd = hidden_dim
        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, hd, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hd), nn.ReLU(inplace=True),
        )
        self.block1 = nn.Sequential(
            nn.Conv1d(hd, hd, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hd), nn.ReLU(inplace=True),
            ResidualFSABlock(hd, dropout=0.15),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(hd, hd, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hd), nn.ReLU(inplace=True),
            ResidualFSABlock(hd, dropout=0.15),
        )
        self.block3 = nn.Sequential(
            nn.Conv1d(hd, hd * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hd * 2), nn.ReLU(inplace=True),
            ResidualFSABlock(hd * 2, dropout=0.15),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        pool_dim = hd * 2 * 2  # avg + max concat → 768
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(pool_dim, hd),
            nn.LayerNorm(hd),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),
            nn.Linear(hd, hd // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hd // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, F]  — batch × timesteps × feature_dim
        Returns:
            logits: [B, num_classes]
        """
        x = x.transpose(1, 2)   # [B, F, T]
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        avg    = self.avg_pool(x).squeeze(-1)
        mx     = self.max_pool(x).squeeze(-1)
        pooled = torch.cat([avg, mx], dim=1)
        return self.classifier(pooled)


# ─────────────────────────────────────────────────────────────
