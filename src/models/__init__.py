"""Module models: kiến trúc FaceCNN / AudioCNN và logic late fusion.

Cấu trúc:
  - `architectures.py` — `FaceCNN` (ResNet-18 ảnh xám), `AudioCNN` (CNN 4 khối trên phổ Mel)
  - `fusion.py`        — `fuse_probs` (arithmetic / geometric), nguồn sự thật duy nhất cho logic fusion
"""
