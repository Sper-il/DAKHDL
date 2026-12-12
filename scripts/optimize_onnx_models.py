#!/usr/bin/env python3
"""
Nén trọng số mô hình ONNX (pure Python + NumPy, không cần cài thêm onnx/onnxruntime)
để tăng tốc độ tải & khởi tạo CNN trên trình duyệt:

- `face_cnn_runs.onnx` (ResNet-18): lượng tử hóa trọng số INT8 đối xứng theo kênh
  (`DequantizeLinear`, axis=0) -> giảm ~4x dung lượng (~42.6 MB -> ~10.7 MB),
  giữ nguyên dự đoán top-1 trên toàn bộ mẫu demo.
- `audio_cnn_runs.onnx` (VGG4): nén trọng số FP16 (`Cast` sang FP32 khi khởi tạo)
  -> giảm ~2x dung lượng (~4.6 MB -> ~2.3 MB), sai số xác suất < 0.001.

Script có tính idempotent: nếu model đã được nén sẵn sẽ tự bỏ qua.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "web" / "public" / "models"


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _parse_fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
    fields: list[tuple[int, int, int | bytes]] = []
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        fnum = tag >> 3
        wtype = tag & 7
        if wtype == 0:
            v, pos = _read_varint(buf, pos)
            fields.append((fnum, wtype, v))
        elif wtype == 1:
            fields.append((fnum, wtype, buf[pos : pos + 8]))
            pos += 8
        elif wtype == 2:
            ln, pos = _read_varint(buf, pos)
            fields.append((fnum, wtype, buf[pos : pos + ln]))
            pos += ln
        elif wtype == 5:
            fields.append((fnum, wtype, buf[pos : pos + 4]))
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wtype}")
    return fields


def _encode_varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _encode_fields(fields: list[tuple[int, int, int | bytes]]) -> bytes:
    out = bytearray()
    for fnum, wtype, val in fields:
        out += _encode_varint((fnum << 3) | wtype)
        if wtype == 0:
            assert isinstance(val, int)
            out += _encode_varint(val)
        elif wtype == 2:
            assert isinstance(val, bytes)
            out += _encode_varint(len(val)) + val
        else:
            assert isinstance(val, bytes)
            out += val
    return bytes(out)


def _make_attr_int(name: str, val: int) -> bytes:
    return _encode_fields([(1, 2, name.encode("utf-8")), (3, 0, val), (20, 0, 2)])


def _make_node(
    op_type: str,
    inputs: list[str],
    outputs: list[str],
    name: str,
    attrs: list[bytes] | None = None,
) -> bytes:
    fields: list[tuple[int, int, int | bytes]] = []
    for inp in inputs:
        fields.append((1, 2, inp.encode("utf-8")))
    for out in outputs:
        fields.append((2, 2, out.encode("utf-8")))
    fields.append((3, 2, name.encode("utf-8")))
    fields.append((4, 2, op_type.encode("utf-8")))
    for attr in attrs or []:
        fields.append((5, 2, attr))
    return _encode_fields(fields)


def _make_tensor(name: str, dims: list[int], dtype: int, raw: bytes) -> bytes:
    fields: list[tuple[int, int, int | bytes]] = [(1, 0, d) for d in dims]
    fields.append((2, 0, dtype))
    fields.append((8, 2, name.encode("utf-8")))
    fields.append((9, 2, raw))
    return _encode_fields(fields)


def compress_onnx_weights(
    src_path: Path,
    dst_path: Path,
    mode: str = "int8",
    min_bytes: int = 4096,
) -> tuple[int, int, int]:
    """
    Nén các trọng số FP32 (ndim >= 2, kích thước >= min_bytes) trong file ONNX.
    Trả về (old_size, new_size, num_compressed_tensors).
    """
    if mode not in ("int8", "fp16"):
        raise ValueError(f"Unsupported mode: {mode} (expected 'int8' or 'fp16')")

    raw_model = src_path.read_bytes()
    old_size = len(raw_model)
    model_fields = _parse_fields(raw_model)
    new_model_fields: list[tuple[int, int, int | bytes]] = []
    compressed_count = 0

    for fnum, wtype, val in model_fields:
        if fnum != 7 or not isinstance(val, bytes):
            new_model_fields.append((fnum, wtype, val))
            continue

        graph_fields = _parse_fields(val)
        new_graph_fields: list[tuple[int, int, int | bytes]] = []
        extra_nodes: list[tuple[int, int, int | bytes]] = []

        for gfnum, gwtype, gval in graph_fields:
            if gfnum == 5 and isinstance(gval, bytes):  # initializer TensorProto
                tf = _parse_fields(gval)
                dims = [v for fn, _, v in tf if fn == 1 and isinstance(v, int)]
                dtype = next((v for fn, _, v in tf if fn == 2 and isinstance(v, int)), 0)
                name = next((v.decode("utf-8") for fn, _, v in tf if fn == 8 and isinstance(v, bytes)), "")
                raw = next((v for fn, _, v in tf if fn == 9 and isinstance(v, bytes)), b"")

                if dtype == 1 and len(dims) >= 2 and len(raw) >= min_bytes:
                    arr = np.frombuffer(raw, dtype=np.float32)
                    if mode == "fp16":
                        qname = f"{name}_f16"
                        new_graph_fields.append(
                            (5, 2, _make_tensor(qname, dims, 10, arr.astype(np.float16).tobytes()))
                        )
                        extra_nodes.append(
                            (
                                1,
                                2,
                                _make_node(
                                    "Cast",
                                    [qname],
                                    [name],
                                    f"{name}_cast_f32",
                                    [_make_attr_int("to", 1)],
                                ),
                            )
                        )
                    else:  # int8 per-channel symmetric
                        mat = arr.reshape(dims[0], -1)
                        max_abs = np.max(np.abs(mat), axis=1)
                        scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
                        q = np.clip(np.round(mat / scales[:, None]), -127, 127).astype(np.int8)
                        qname = f"{name}_i8"
                        sname = f"{name}_scale"
                        new_graph_fields.append((5, 2, _make_tensor(qname, dims, 3, q.tobytes())))
                        new_graph_fields.append((5, 2, _make_tensor(sname, [dims[0]], 1, scales.tobytes())))
                        extra_nodes.append(
                            (
                                1,
                                2,
                                _make_node(
                                    "DequantizeLinear",
                                    [qname, sname],
                                    [name],
                                    f"{name}_deq_f32",
                                    [_make_attr_int("axis", 0)],
                                ),
                            )
                        )
                    compressed_count += 1
                    continue

            new_graph_fields.append((gfnum, gwtype, gval))

        # Đặt node giải nén lên đầu graph để đảm bảo thứ tự topo
        final_graph_fields = extra_nodes + new_graph_fields
        new_model_fields.append((7, 2, _encode_fields(final_graph_fields)))

    if compressed_count == 0:
        return old_size, old_size, 0

    out_bytes = _encode_fields(new_model_fields)
    dst_path.write_bytes(out_bytes)
    return old_size, len(out_bytes), compressed_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nén trọng số ONNX (INT8 cho FaceCNN, FP16 cho AudioCNN) để tăng tốc nạp trên web."
    )
    parser.add_argument(
        "--face-mode",
        choices=("int8", "fp16"),
        default="int8",
        help="Chế độ nén cho face_cnn_runs.onnx (mặc định: int8)",
    )
    parser.add_argument(
        "--audio-mode",
        choices=("int8", "fp16"),
        default="fp16",
        help="Chế độ nén cho audio_cnn_runs.onnx (mặc định: fp16)",
    )
    args = parser.parse_args()

    targets = [
        (MODELS_DIR / "face_cnn_runs.onnx", args.face_mode),
        (MODELS_DIR / "audio_cnn_runs.onnx", args.audio_mode),
    ]

    for path, mode in targets:
        if not path.is_file():
            print(f"[SKIP] Không tìm thấy {path}")
            continue
        old_b, new_b, count = compress_onnx_weights(path, path, mode=mode)
        if count == 0:
            print(f"[OK] {path.name} đã được tối ưu sẵn ({old_b / 1048576:.2f} MB)")
        else:
            ratio = old_b / max(1, new_b)
            print(
                f"[OPTIMIZED] {path.name} ({mode.upper()}, {count} tensors): "
                f"{old_b / 1048576:.2f} MB -> {new_b / 1048576:.2f} MB (nhẹ hơn {ratio:.2f}x)"
            )


if __name__ == "__main__":
    main()
