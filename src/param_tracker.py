"""Theo dõi từng tensor tham số của mô hình: mức độ thay đổi sau mỗi epoch và độ lớn gradient."""
from __future__ import annotations

import torch


class BoTheoDoiThamSo:
    """Lưu mốc tham số đầu mỗi epoch và lấy mẫu chuẩn gradient định kỳ để xuất ra params.csv."""

    def __init__(self, mo_hinh, moi_so_buoc: int = 10):
        cac_cap = [(ten, tham_so) for ten, tham_so in mo_hinh.named_parameters() if tham_so.requires_grad]
        self.names = [ten for ten, _ in cac_cap]                      # Danh sách tên các tensor tham số
        self.params = [tham_so for _, tham_so in cac_cap]             # Danh sách tham chiếu tensor tham số
        self.prev = [tham_so.detach().clone() for tham_so in self.params]  # Bản sao trọng số ở cuối epoch trước
        self.every = max(1, int(moi_so_buoc))                         # Chu kỳ bước lấy mẫu gradient
        self._dat_lai()

    def _dat_lai(self):
        """Đặt lại bộ tích lũy tổng và cực đại của chuẩn gradient cho epoch mới."""
        thiet_bi = self.params[0].device
        self.gsum = torch.zeros(len(self.params), device=thiet_bi)    # Tổng chuẩn L2 của gradient từng tensor
        self.gmax = torch.zeros(len(self.params), device=thiet_bi)    # Giá trị cực đại chuẩn L2 của gradient
        self.gcount = 0                                               # Số lần lấy mẫu hợp lệ trong epoch

    @torch.no_grad()
    def lay_mau_gradient(self, buoc_toan_cuc: int):
        """Gọi sau `backward()` (và sau `unscale_`) nhưng trước `optimizer.step()`."""
        if buoc_toan_cuc % self.every:
            return
        danh_sach_grad = [tham_so.grad for tham_so in self.params]
        if any(grad is None for grad in danh_sach_grad):
            return
        try:
            chuan_grad = torch.stack(torch._foreach_norm(danh_sach_grad))
        except Exception:
            chuan_grad = torch.stack([grad.norm() for grad in danh_sach_grad])
        if not bool(torch.isfinite(chuan_grad).all()):
            return  # Bước bị tràn số (overflow trong AMP) -> bỏ qua mẫu này
        self.gsum += chuan_grad
        self.gmax = torch.maximum(self.gmax, chuan_grad)
        self.gcount += 1

    @torch.no_grad()
    def dong_thong_ke_epoch(self, so_epoch: int):
        """Tạo một dòng thống kê cho mỗi tensor tham số sau 1 epoch và cập nhật mốc so sánh cho epoch kế tiếp."""
        grad_trung_binh = (self.gsum / max(1, self.gcount)).cpu().tolist()
        grad_lon_nhat = self.gmax.cpu().tolist()
        danh_sach_dong = []
        for chi_so, (ten, tham_so) in enumerate(zip(self.names, self.params)):
            trong_so = tham_so.detach()
            trong_so_cu = self.prev[chi_so]
            chuan_trong_so = trong_so.norm().item()
            chuan_thay_doi = (trong_so - trong_so_cu).norm().item()
            danh_sach_dong.append({
                "epoch": so_epoch,
                "param": ten,
                "shape": "x".join(map(str, trong_so.shape)),
                "numel": trong_so.numel(),
                "w_norm": chuan_trong_so,
                "w_mean": trong_so.mean().item(),
                "w_std": trong_so.std().item() if trong_so.numel() > 1 else 0.0,
                "w_min": trong_so.min().item(),
                "w_max": trong_so.max().item(),
                "delta_norm": chuan_thay_doi,
                "update_ratio": chuan_thay_doi / (trong_so_cu.norm().item() + 1e-12),
                "grad_norm_mean": grad_trung_binh[chi_so],
                "grad_norm_max": grad_lon_nhat[chi_so],
                "grad_samples": self.gcount,
            })
            self.prev[chi_so] = trong_so.clone()
        self._dat_lai()
        return danh_sach_dong

    # Bí danh phương thức tiếng Anh giữ tương thích ngược
    _reset = _dat_lai
    sample_grads = lay_mau_gradient
    epoch_rows = dong_thong_ke_epoch


# Bí danh lớp tiếng Anh giữ tương thích ngược
ParamTracker = BoTheoDoiThamSo
