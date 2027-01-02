"""Late fusion (Bước 5): kết hợp điểm số của nhánh mặt và nhánh tiếng ở mức xác suất.

Hai nhánh được huấn luyện độc lập (mỗi nhánh một đầu vào và một tập Test riêng),
fusion chỉ cộng/trung bình có trọng số xác suất đầu ra của hai nhánh:

    p_fused = w_face * p_face + (1 - w_face) * p_audio            (arithmetic)
    p_fused ∝ p_face ** w_face * p_audio ** (1 - w_face)        (geometric)

Lưu ý về dữ liệu: ``face_test`` (RAF-DB) và ``audio_test`` (TESS) là hai tập độc
lập, không tồn tại cặp ảnh+giọng của cùng một người. Vì vậy late fusion ở đây là
cách kết hợp dự đoán của hai model, không phải một mẫu đầu vào đồng thời.
Trọng số ``face_weight`` mặc định cố định 0.5; có thể đặt learnable=True để học
khi fine-tune chung (nên chọn trọng số trên Validation, không chọn trên Test).
"""

from __future__ import annotations

import torch
from torch import nn


def combine_probabilities(
    p_face: torch.Tensor,
    p_audio: torch.Tensor,
    face_weight: float = 0.5,
) -> torch.Tensor:
    """Trộn hai ma trận xác suất cùng shape (B, num_classes) với trọng số cho nhánh mặt."""
    if p_face.shape != p_audio.shape:
        raise ValueError(f"Shape xác suất hai nhánh phải khớp: {tuple(p_face.shape)} vs {tuple(p_audio.shape)}")
    if not 0.0 <= face_weight <= 1.0:
        raise ValueError(f"face_weight phải nằm trong [0, 1], nhận {face_weight}.")
    fused = face_weight * p_face + (1.0 - face_weight) * p_audio
    return fused / fused.sum(dim=1, keepdim=True).clamp_min(1e-12)


def combine_probabilities_geometric(
    p_face: torch.Tensor,
    p_audio: torch.Tensor,
    face_weight: float = 0.5,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Late fusion hình học: p ∝ p_face^w * p_audio^(1-w), chuẩn hoá lại.

    Tương đương trung bình có trọng số của log-xác suất, nên xác suất phải
    được cộng ở miền log; lớp bị một nhánh cho xác suất ~0 sẽ bị triệt tiêu,
    vì vậy dùng eps chặn dưới trước khi lấy log.
    """
    if p_face.shape != p_audio.shape:
        raise ValueError(f"Shape xác suất hai nhánh phải khớp: {tuple(p_face.shape)} vs {tuple(p_audio.shape)}")
    if not 0.0 <= face_weight <= 1.0:
        raise ValueError(f"face_weight phải nằm trong [0, 1], nhận {face_weight}.")
    log_fused = (face_weight * torch.log(p_face.clamp_min(eps))
                 + (1.0 - face_weight) * torch.log(p_audio.clamp_min(eps)))
    fused = torch.exp(log_fused)
    return fused / fused.sum(dim=1, keepdim=True).clamp_min(1e-12)


class LateFusionModel(nn.Module):
    """Bọc hai nhánh đã train độc lập và hợp nhất bằng trung bình có trọng số xác suất."""

    def __init__(
        self,
        face_model: nn.Module,
        audio_model: nn.Module,
        face_weight: float = 0.5,
        learnable_weight: bool = False,
        method: str = "arithmetic",
    ) -> None:
        super().__init__()
        if not 0.0 < face_weight < 1.0:
            raise ValueError(f"face_weight phải nằm trong (0, 1), nhận {face_weight}.")
        if method not in ("arithmetic", "geometric"):
            raise ValueError(f"method phải là 'arithmetic' hoặc 'geometric', nhận {method!r}.")
        self.method = str(method)
        self.face_model = face_model
        self.audio_model = audio_model
        if learnable_weight:
            logit = torch.log(torch.tensor(face_weight / (1.0 - face_weight)))
            self.weight_logit = nn.Parameter(logit)
            self.register_buffer("_fixed_weight", torch.tensor(float(face_weight)))
        else:
            self.weight_logit = None
            self.register_buffer("_fixed_weight", torch.tensor(float(face_weight)))

    @property
    def face_weight(self) -> torch.Tensor:
        """Trọng số hiện tại của nhánh mặt dưới dạng tensor."""
        if self.weight_logit is not None:
            return torch.sigmoid(self.weight_logit)
        return self._fixed_weight

    def forward_parts(
        self, x_face: torch.Tensor, x_audio: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        logits_face = self.face_model(x_face)
        logits_audio = self.audio_model(x_audio)
        p_face = torch.softmax(logits_face, dim=1)
        p_audio = torch.softmax(logits_audio, dim=1)
        w = self.face_weight
        if self.method == "geometric":
            fused = combine_probabilities_geometric(p_face, p_audio, float(w))
        else:
            fused = w * p_face + (1.0 - w) * p_audio
            fused = fused / fused.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return {
            "logits_face": logits_face,
            "logits_audio": logits_audio,
            "probs_face": p_face,
            "probs_audio": p_audio,
            "probs_fused": fused,
        }

    def forward(self, x_face: torch.Tensor, x_audio: torch.Tensor) -> torch.Tensor:
        """Trả log-xác suất đã hợp nhất, dùng làm logits với CrossEntropy khi train chung."""
        probs = self.forward_parts(x_face, x_audio)["probs_fused"]
        return torch.log(probs.clamp_min(1e-12))

    @torch.no_grad()
    def predict_proba(self, x_face: torch.Tensor, x_audio: torch.Tensor) -> torch.Tensor:
        return self.forward_parts(x_face, x_audio)["probs_fused"]


def build_fusion_model(
    face_model: nn.Module,
    audio_model: nn.Module,
    face_weight: float = 0.5,
    learnable_weight: bool = False,
    method: str = "arithmetic",
) -> LateFusionModel:
    return LateFusionModel(
        face_model=face_model,
        audio_model=audio_model,
        face_weight=face_weight,
        learnable_weight=learnable_weight,
        method=method,
    )
