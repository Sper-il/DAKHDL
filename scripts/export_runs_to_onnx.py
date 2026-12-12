#!/usr/bin/env python3
"""
Xuất trực tiếp **2 mô hình duy nhất** của project sang ONNX chuẩn (opset 13):
  1. Khuôn mặt: `results/runs/20261202-055803/best.pt` -> `web/public/models/face_cnn_runs.onnx`
     (FaceCNN = ResNet-18 1 kênh, input 96x96, 7 lớp)
  2. Giọng nói: `results/runs/20261117-063812/best.pt` -> `web/public/models/audio_cnn_runs.onnx`
     (AudioCNN = CNN VGG-style 4 khối, input log-mel 128x128, 7 lớp)

Thiết kế cuối cùng KHÔNG có nhánh phụ (`part_head` 3 vùng, `tone_head` dải tần) —
script vẫn giữ đoạn kiểm tra `has_part_head` / `has_tone_head` để tương thích ngược
với checkpoint cũ, nhưng với checkpoint hiện tại cả hai đều là `False`.
"""
import csv
import io
import json
import math
import pickle
import struct
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "results" / "runs"
OUT_DIR = ROOT / "web" / "public" / "models"

# Run mặt / tiếng / fusion — mặc định dò trong `results/runs/<timestamp>/`
# (ghi đè bằng --face-run / --audio-run / --fusion-run nếu cần)
FACE_RUN = ROOT / "results" / "runs" / "20261202-055803"
AUDIO_RUN = ROOT / "results" / "runs" / "20261117-063812"
FUSION_RUN = ROOT / "results" / "runs" / "20261204-0100"
FACE_CKPT = FACE_RUN / "best.pt"
AUDIO_CKPT = AUDIO_RUN / "best.pt"


class _StorageRef:
    def __init__(self, *args):
        self.args = args


class _TorchUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("torch"):
            if "Storage" in name:
                return name
            return lambda *a, **kw: a
        return super().find_class(module, name)

    def persistent_load(self, pid):
        return _StorageRef(*pid)


def load_pt_checkpoint(pt_path: Path):
    with zipfile.ZipFile(pt_path, "r") as zf:
        names = zf.namelist()
        pkl_entry = [n for n in names if n.endswith("data.pkl")][0]
        prefix = pkl_entry[:-len("data.pkl")]
        meta = _TorchUnpickler(io.BytesIO(zf.read(pkl_entry))).load()

        tensors = {}
        for key, val in meta["model"].items():
            storage_ref, offset, shape, _stride = val[:4]
            dtype_name = storage_ref.args[1]
            data_key = storage_ref.args[2]
            raw_bytes = zf.read(f"{prefix}data/{data_key}")
            numel = 1
            for d in shape:
                numel *= d
            if "Float" in dtype_name:
                byte_off = offset * 4
                chunk = raw_bytes[byte_off: byte_off + numel * 4]
                floats = list(struct.unpack(f"<{numel}f", chunk))
                tensors[key] = (shape, floats)
        return meta, tensors


def fold_conv_bn(tensors, conv_prefix: str, bn_prefix: str, eps: float = 1e-5):
    w_shape, w_vals = tensors[f"{conv_prefix}.weight"]
    _, gamma = tensors[f"{bn_prefix}.weight"]
    _, beta = tensors[f"{bn_prefix}.bias"]
    _, mean = tensors[f"{bn_prefix}.running_mean"]
    _, var = tensors[f"{bn_prefix}.running_var"]

    out_channels = w_shape[0]
    per_oc = len(w_vals) // out_channels

    scales = [gamma[c] / math.sqrt(var[c] + eps) for c in range(out_channels)]
    fused_bias = [beta[c] - mean[c] * scales[c] for c in range(out_channels)]

    fused_w = [0.0] * len(w_vals)
    for c in range(out_channels):
        s = scales[c]
        base = c * per_oc
        for j in range(per_oc):
            fused_w[base + j] = w_vals[base + j] * s

    w_bytes = struct.pack(f"<{len(fused_w)}f", *fused_w)
    b_bytes = struct.pack(f"<{out_channels}f", *fused_bias)
    return w_shape, w_bytes, (out_channels,), b_bytes


def pack_f32(floats):
    return struct.pack(f"<{len(floats)}f", *floats)


def _varint(val: int) -> bytes:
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


def _field_varint(field_num: int, val: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(val)


def _field_f32(field_num: int, val: float) -> bytes:
    return _varint((field_num << 3) | 5) + struct.pack("<f", val)


def _field_bytes(field_num: int, payload: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(payload)) + payload


def _field_str(field_num: int, text: str) -> bytes:
    return _field_bytes(field_num, text.encode("utf-8"))


def make_attr_int(name: str, val: int) -> bytes:
    return _field_str(1, name) + _field_varint(3, val) + _field_varint(20, 2)


def make_attr_float(name: str, val: float) -> bytes:
    return _field_str(1, name) + _field_f32(2, val) + _field_varint(20, 1)


def make_attr_ints(name: str, vals: list[int]) -> bytes:
    body = _field_str(1, name)
    for v in vals:
        body += _field_varint(8, v)
    body += _field_varint(20, 7)
    return body


def make_node(op_type: str, inputs: list[str], outputs: list[str], name: str, attrs: list[bytes] = None) -> bytes:
    body = b""
    for inp in inputs:
        body += _field_str(1, inp)
    for out in outputs:
        body += _field_str(2, out)
    body += _field_str(3, name)
    body += _field_str(4, op_type)
    for a in (attrs or []):
        body += _field_bytes(5, a)
    return body


def make_tensor(name: str, shape: tuple[int, ...], raw_f32: bytes) -> bytes:
    body = b""
    for d in shape:
        body += _field_varint(1, d)
    body += _field_varint(2, 1)  # FLOAT = 1
    body += _field_str(8, name)
    body += _field_bytes(9, raw_f32)
    return body


def make_tensor_i64(name: str, vals: list[int]) -> bytes:
    body = _field_varint(1, len(vals))
    body += _field_varint(2, 7)  # INT64 = 7
    body += _field_str(8, name)
    body += _field_bytes(9, struct.pack(f"<{len(vals)}q", *vals))
    return body


def make_value_info(name: str, shape: list[int]) -> bytes:
    shape_proto = b""
    for d in shape:
        shape_proto += _field_bytes(1, _field_varint(1, d))
    tensor_type = _field_varint(1, 1) + _field_bytes(2, shape_proto)
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def make_onnx_model(graph_name: str, inputs: list[bytes], outputs: list[bytes],
                    nodes: list[bytes], initializers: list[bytes]) -> bytes:
    graph = b""
    for n in nodes:
        graph += _field_bytes(1, n)
    graph += _field_str(2, graph_name)
    for init in initializers:
        graph += _field_bytes(5, init)
    for inp in inputs:
        graph += _field_bytes(11, inp)
    for out in outputs:
        graph += _field_bytes(12, out)

    opset = _field_str(1, "") + _field_varint(2, 13)
    model = (
        _field_varint(1, 7)
        + _field_str(2, "emotion-combined-1model-exporter")
        + _field_bytes(7, graph)
        + _field_bytes(8, opset)
    )
    return model


def add_slice_pool_flat(inits: list[bytes], nodes: list[bytes], src: str, tag: str, start: int, end: int, axis: int) -> str:
    s_name, e_name, a_name = f"{tag}_s", f"{tag}_e", f"{tag}_ax"
    sl_out, gap_out, fl_out = f"{tag}_sl", f"{tag}_gap", f"{tag}_flat"
    inits.append(make_tensor_i64(s_name, [start]))
    inits.append(make_tensor_i64(e_name, [end]))
    inits.append(make_tensor_i64(a_name, [axis]))
    nodes.append(make_node("Slice", [src, s_name, e_name, a_name], [sl_out], f"{tag}_slice_op"))
    nodes.append(make_node("GlobalAveragePool", [sl_out], [gap_out], f"{tag}_gap_op"))
    nodes.append(make_node("Flatten", [gap_out], [fl_out], f"{tag}_flat_op", [make_attr_int("axis", 1)]))
    return fl_out


def export_face_cnn():
    meta, tensors = load_pt_checkpoint(FACE_CKPT)
    input_size = int(meta.get("cfg", {}).get("model", {}).get("input_size", 96))
    remove_maxpool = bool(meta.get("cfg", {}).get("model", {}).get("remove_maxpool", False))
    has_part_head = "part_head.1.weight" in tensors
    inits = []
    nodes = []

    def add_fused_conv(tag: str, x_in: str, conv_p: str, bn_p: str, kernel: int, stride: int, pad: int) -> str:
        ws, wb, bs, bb = fold_conv_bn(tensors, conv_p, bn_p)
        w_name, b_name, y_name = f"{tag}_w", f"{tag}_b", f"{tag}_out"
        inits.append(make_tensor(w_name, ws, wb))
        inits.append(make_tensor(b_name, bs, bb))
        nodes.append(make_node(
            "Conv",
            [x_in, w_name, b_name],
            [y_name],
            f"{tag}_conv",
            [
                make_attr_ints("kernel_shape", [kernel, kernel]),
                make_attr_ints("strides", [stride, stride]),
                make_attr_ints("pads", [pad, pad, pad, pad]),
            ],
        ))
        return y_name

    x = add_fused_conv("stem", "input", "backbone.conv1", "backbone.bn1", 7, 2, 3)
    nodes.append(make_node("Relu", [x], ["stem_relu"], "stem_relu_op"))
    if remove_maxpool:
        cur = "stem_relu"
    else:
        nodes.append(make_node(
            "MaxPool",
            ["stem_relu"],
            ["stem_pool"],
            "stem_maxpool",
            [
                make_attr_ints("kernel_shape", [3, 3]),
                make_attr_ints("strides", [2, 2]),
                make_attr_ints("pads", [1, 1, 1, 1]),
            ],
        ))
        cur = "stem_pool"

    for layer_idx in range(1, 5):
        for block_idx in range(2):
            prefix = f"backbone.layer{layer_idx}.{block_idx}"
            tag = f"l{layer_idx}_b{block_idx}"
            stride1 = 2 if (layer_idx >= 2 and block_idx == 0) else 1

            c1 = add_fused_conv(f"{tag}_c1", cur, f"{prefix}.conv1", f"{prefix}.bn1", 3, stride1, 1)
            r1 = f"{tag}_r1"
            nodes.append(make_node("Relu", [c1], [r1], f"{tag}_relu1"))

            c2 = add_fused_conv(f"{tag}_c2", r1, f"{prefix}.conv2", f"{prefix}.bn2", 3, 1, 1)

            if f"{prefix}.downsample.0.weight" in tensors:
                identity = add_fused_conv(
                    f"{tag}_ds", cur, f"{prefix}.downsample.0", f"{prefix}.downsample.1", 1, 2, 0
                )
            else:
                identity = cur

            added = f"{tag}_add"
            out_relu = f"{tag}_out"
            nodes.append(make_node("Add", [c2, identity], [added], f"{tag}_add_op"))
            nodes.append(make_node("Relu", [added], [out_relu], f"{tag}_relu2"))
            cur = out_relu

    # Nhánh toàn cục
    nodes.append(make_node("GlobalAveragePool", [cur], ["gap_out"], "gap"))
    nodes.append(make_node("Flatten", ["gap_out"], ["flat_out"], "flatten", [make_attr_int("axis", 1)]))

    fc_key = "backbone.fc.1" if "backbone.fc.1.weight" in tensors else "backbone.fc"
    fc_w_shape, fc_w = tensors[f"{fc_key}.weight"]
    fc_b_shape, fc_b = tensors[f"{fc_key}.bias"]
    num_classes = int(fc_w_shape[0])

    inits.append(make_tensor("fc_w", fc_w_shape, pack_f32(fc_w)))
    inits.append(make_tensor("fc_b", fc_b_shape, pack_f32(fc_b)))
    global_out_name = "logits_global" if has_part_head else "output"
    nodes.append(make_node(
        "Gemm",
        ["flat_out", "fc_w", "fc_b"],
        [global_out_name],
        "fc_gemm",
        [make_attr_int("transB", 1), make_attr_float("alpha", 1.0), make_attr_float("beta", 1.0)],
    ))

    # Nhánh 3 vùng giải phẫu khuôn mặt (Lông mày + Mắt/Gò má + Miệng)
    if has_part_head:
        p_brows = add_slice_pool_flat(inits, nodes, cur, "part_brows", 0, 1, 2)
        p_eyes = add_slice_pool_flat(inits, nodes, cur, "part_eyes", 1, 2, 2)
        p_mouth = add_slice_pool_flat(inits, nodes, cur, "part_mouth", 2, 3, 2)
        nodes.append(make_node(
            "Concat",
            [p_brows, p_eyes, p_mouth],
            ["parts_cat"],
            "parts_concat",
            [make_attr_int("axis", 1)],
        ))

        ph1_ws, ph1_w = tensors["part_head.1.weight"]
        ph1_bs, ph1_b = tensors["part_head.1.bias"]
        inits.append(make_tensor("ph1_w", ph1_ws, pack_f32(ph1_w)))
        inits.append(make_tensor("ph1_b", ph1_bs, pack_f32(ph1_b)))
        nodes.append(make_node(
            "Gemm",
            ["parts_cat", "ph1_w", "ph1_b"],
            ["ph1_out"],
            "ph1_gemm",
            [make_attr_int("transB", 1), make_attr_float("alpha", 1.0), make_attr_float("beta", 1.0)],
        ))
        nodes.append(make_node("Relu", ["ph1_out"], ["ph1_relu"], "ph1_relu_op"))

        ph2_ws, ph2_w = tensors["part_head.4.weight"]
        ph2_bs, ph2_b = tensors["part_head.4.bias"]
        inits.append(make_tensor("ph2_w", ph2_ws, pack_f32(ph2_w)))
        inits.append(make_tensor("ph2_b", ph2_bs, pack_f32(ph2_b)))
        nodes.append(make_node(
            "Gemm",
            ["ph1_relu", "ph2_w", "ph2_b"],
            ["logits_parts"],
            "ph2_gemm",
            [make_attr_int("transB", 1), make_attr_float("alpha", 1.0), make_attr_float("beta", 1.0)],
        ))
        nodes.append(make_node("Add", ["logits_global", "logits_parts"], ["output"], "logits_sum_face"))

    onnx_bytes = make_onnx_model(
        f"FaceCNN_Regional_{num_classes}C",
        [make_value_info("input", [1, 1, input_size, input_size])],
        [make_value_info("output", [1, num_classes])],
        nodes,
        inits,
    )
    out_path = OUT_DIR / "face_cnn_runs.onnx"
    out_path.write_bytes(onnx_bytes)
    n_params = sum(math.prod(s) for k, (s, _) in tensors.items() if not k.endswith(("running_mean", "running_var")))
    print(
        f"[SAVED] {out_path.name} ({len(onnx_bytes) / 1024 / 1024:.2f} MB) | "
        f"classes={num_classes}, part_head={has_part_head}, mean={meta['mean']:.6f}, std={meta['std']:.6f}"
    )
    return meta, num_classes, input_size, n_params


def export_audio_cnn():
    meta, tensors = load_pt_checkpoint(AUDIO_CKPT)
    has_tone_head = "tone_head.1.weight" in tensors
    inits = []
    nodes = []
    cur = "input"

    for b in range(4):
        for sub_idx, (c_idx, bn_idx) in enumerate([(0, 1), (3, 4)]):
            tag = f"blk{b}_c{sub_idx}"
            ws, wb, bs, bb = fold_conv_bn(tensors, f"features.{b}.{c_idx}", f"features.{b}.{bn_idx}")
            w_name, b_name, c_out, r_out = f"{tag}_w", f"{tag}_b", f"{tag}_conv", f"{tag}_relu"
            inits.append(make_tensor(w_name, ws, wb))
            inits.append(make_tensor(b_name, bs, bb))
            nodes.append(make_node(
                "Conv",
                [cur, w_name, b_name],
                [c_out],
                f"{tag}_conv_op",
                [
                    make_attr_ints("kernel_shape", [3, 3]),
                    make_attr_ints("strides", [1, 1]),
                    make_attr_ints("pads", [1, 1, 1, 1]),
                ],
            ))
            nodes.append(make_node("Relu", [c_out], [r_out], f"{tag}_relu_op"))
            cur = r_out

        p_out = f"blk{b}_pool"
        nodes.append(make_node(
            "MaxPool",
            [cur],
            [p_out],
            f"blk{b}_maxpool",
            [make_attr_ints("kernel_shape", [2, 2]), make_attr_ints("strides", [2, 2])],
        ))
        cur = p_out

    nodes.append(make_node("GlobalAveragePool", [cur], ["gap_out"], "gap"))
    nodes.append(make_node("Flatten", ["gap_out"], ["flat_out"], "flatten", [make_attr_int("axis", 1)]))

    h1_ws, h1_w = tensors["head.2.weight"]
    h1_bs, h1_b = tensors["head.2.bias"]
    inits.append(make_tensor("head1_w", h1_ws, pack_f32(h1_w)))
    inits.append(make_tensor("head1_b", h1_bs, pack_f32(h1_b)))
    nodes.append(make_node(
        "Gemm",
        ["flat_out", "head1_w", "head1_b"],
        ["head1_out"],
        "head1_gemm",
        [make_attr_int("transB", 1), make_attr_float("alpha", 1.0), make_attr_float("beta", 1.0)],
    ))
    nodes.append(make_node("Relu", ["head1_out"], ["head1_relu"], "head1_relu_op"))

    h2_ws, h2_w = tensors["head.5.weight"]
    h2_bs, h2_b = tensors["head.5.bias"]
    num_classes = int(h2_ws[0])

    inits.append(make_tensor("head2_w", h2_ws, pack_f32(h2_w)))
    inits.append(make_tensor("head2_b", h2_bs, pack_f32(h2_b)))
    global_out_name = "logits_global" if has_tone_head else "output"
    nodes.append(make_node(
        "Gemm",
        ["head1_relu", "head2_w", "head2_b"],
        [global_out_name],
        "head2_gemm",
        [make_attr_int("transB", 1), make_attr_float("alpha", 1.0), make_attr_float("beta", 1.0)],
    ))

    # Nhánh dải tần Nốt Trầm / Trung / Cao & Ngữ điệu Đầu - Cuối câu
    if has_tone_head:
        b_low = add_slice_pool_flat(inits, nodes, cur, "tone_low", 0, 2, 2)
        b_mid = add_slice_pool_flat(inits, nodes, cur, "tone_mid", 2, 5, 2)
        b_high = add_slice_pool_flat(inits, nodes, cur, "tone_high", 5, 8, 2)
        t_early = add_slice_pool_flat(inits, nodes, cur, "tone_early", 0, 4, 3)
        t_late = add_slice_pool_flat(inits, nodes, cur, "tone_late", 4, 8, 3)
        nodes.append(make_node(
            "Concat",
            [b_low, b_mid, b_high, t_early, t_late],
            ["tone_cat"],
            "tone_concat",
            [make_attr_int("axis", 1)],
        ))

        th1_ws, th1_w = tensors["tone_head.1.weight"]
        th1_bs, th1_b = tensors["tone_head.1.bias"]
        inits.append(make_tensor("th1_w", th1_ws, pack_f32(th1_w)))
        inits.append(make_tensor("th1_b", th1_bs, pack_f32(th1_b)))
        nodes.append(make_node(
            "Gemm",
            ["tone_cat", "th1_w", "th1_b"],
            ["th1_out"],
            "th1_gemm",
            [make_attr_int("transB", 1), make_attr_float("alpha", 1.0), make_attr_float("beta", 1.0)],
        ))
        nodes.append(make_node("Relu", ["th1_out"], ["th1_relu"], "th1_relu_op"))

        th2_ws, th2_w = tensors["tone_head.4.weight"]
        th2_bs, th2_b = tensors["tone_head.4.bias"]
        inits.append(make_tensor("th2_w", th2_ws, pack_f32(th2_w)))
        inits.append(make_tensor("th2_b", th2_bs, pack_f32(th2_b)))
        nodes.append(make_node(
            "Gemm",
            ["th1_relu", "th2_w", "th2_b"],
            ["logits_tone"],
            "th2_gemm",
            [make_attr_int("transB", 1), make_attr_float("alpha", 1.0), make_attr_float("beta", 1.0)],
        ))
        nodes.append(make_node("Add", ["logits_global", "logits_tone"], ["output"], "logits_sum_audio"))

    onnx_bytes = make_onnx_model(
        f"AudioCNN_PitchBand_{num_classes}C",
        [make_value_info("input", [1, 1, 128, 128])],
        [make_value_info("output", [1, num_classes])],
        nodes,
        inits,
    )
    out_path = OUT_DIR / "audio_cnn_runs.onnx"
    out_path.write_bytes(onnx_bytes)
    n_params = sum(math.prod(s) for k, (s, _) in tensors.items() if not k.endswith(("running_mean", "running_var")))
    print(
        f"[SAVED] {out_path.name} ({len(onnx_bytes) / 1024 / 1024:.2f} MB) | "
        f"classes={num_classes}, tone_head={has_tone_head}, mean={meta['mean']:.6f}, std={meta['std']:.6f}"
    )
    return meta, num_classes, n_params


def export_runs_metadata(face_meta, num_classes: int, input_size: int, face_params: int, audio_meta, audio_params: int):
    face_res = json.loads((FACE_RUN / "results.json").read_text(encoding="utf-8"))
    audio_res = json.loads((AUDIO_RUN / "results.json").read_text(encoding="utf-8"))
    fusion_res = json.loads((FUSION_RUN / "fusion_results.json").read_text(encoding="utf-8"))

    curve = []
    with open(FUSION_RUN / "fusion_curve.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            curve.append({k: round(float(v), 4) for k, v in row.items()})

    best_row = fusion_res["rows"][-1]
    summary = {
        "num_classes": num_classes,
        "combined_sources": "data/ + results/runs/ (Knowledge-Distilled Regional FaceCNN + Pitch-Band AudioCNN)",
        "face_cnn": {
            "checkpoint": f"results/runs/{FACE_RUN.name}/best.pt",
            "architecture": f"FaceCNN ResNet-18 + Vùng Mày/Mắt/Miệng ({input_size}x{input_size}, {num_classes} lớp)",
            "params": int(face_params),
            "best_epoch": int(face_meta["epoch"]),
            "mean": float(face_meta["mean"]),
            "std": float(face_meta["std"]),
            "input_size": input_size,
            "test_acc": round(float(face_res["splits"]["test"]["acc"]), 4),
            "test_macro_f1": round(float(face_res["splits"]["test"]["macro_f1"]), 4),
            "per_class": face_res["splits"]["test"]["per_class"],
        },
        "audio_cnn": {
            "checkpoint": f"results/runs/{AUDIO_RUN.name}/best.pt",
            "architecture": f"AudioCNN VGG4 + Dải Tần Trầm/Trung/Cao (128x128 Mel, {num_classes} lớp)",
            "params": int(audio_params),
            "best_epoch": int(audio_meta["epoch"]),
            "mean": float(audio_meta["mean"]),
            "std": float(audio_meta["std"]),
            "mel_size": 128,
            "test_acc": round(float(audio_res["splits"]["test"]["acc"]), 4),
            "test_macro_f1": round(float(audio_res["splits"]["test"]["macro_f1"]), 4),
            "by_source": audio_res["splits"]["test"].get("by_source", {}),
            "per_class": audio_res["splits"]["test"]["per_class"],
        },
        "fusion": {
            "run": f"results/runs/{FUSION_RUN.name}",
            "method": fusion_res["method"],
            "w_face_best": fusion_res["w_face_best_on_val"],
            "test_acc": round(float(best_row["acc_mean"]), 4),
            "test_macro_f1": round(float(best_row["macro_f1_mean"]), 4),
            "f1_per_class": best_row["f1_per_class"],
            "curve": curve,
        },
    }

    meta_path = OUT_DIR / "runs_metadata.json"
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {meta_path.name}")


if __name__ == "__main__":
    import argparse  # noqa: PLC0415 - import động, chỉ khi chạy CLI

    bo_phan_tich = argparse.ArgumentParser(
        description="Export checkpoint .pt -> ONNX + sinh runs_metadata.json cho web client.")
    bo_phan_tich.add_argument("--face-run", default=str(FACE_RUN),
                              help="Thư mục run nhánh mặt (chứa best.pt + results.json)")
    bo_phan_tich.add_argument("--audio-run", default=str(AUDIO_RUN),
                              help="Thư mục run nhánh tiếng (chứa best.pt + results.json)")
    bo_phan_tich.add_argument("--fusion-run", default=str(FUSION_RUN),
                              help="Thư mục run fusion (chứa fusion_results.json + fusion_curve.csv)")
    tham_so = bo_phan_tich.parse_args()

    FACE_RUN = Path(tham_so.face_run).resolve()
    AUDIO_RUN = Path(tham_so.audio_run).resolve()
    FUSION_RUN = Path(tham_so.fusion_run).resolve()
    FACE_CKPT = FACE_RUN / "best.pt"
    AUDIO_CKPT = AUDIO_RUN / "best.pt"

    for duong_dan, ten in ((FACE_CKPT, "face"), (AUDIO_CKPT, "audio")):
        if not duong_dan.is_file():
            raise SystemExit(f"[LỖI] Không tìm thấy {duong_dan}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fm, nc, f_sz, fp = export_face_cnn()
    am, _, ap = export_audio_cnn()
    export_runs_metadata(fm, nc, f_sz, fp, am, ap)

    # Nén trọng số tự động (FaceCNN INT8 ~4x, AudioCNN FP16 ~2x) để tăng tốc nạp trên web
    from optimize_onnx_models import compress_onnx_weights  # noqa: PLC0415

    for fname, mode in (("face_cnn_runs.onnx", "int8"), ("audio_cnn_runs.onnx", "fp16")):
        fpath = OUT_DIR / fname
        old_b, new_b, count = compress_onnx_weights(fpath, fpath, mode=mode)
        if count > 0:
            print(
                f"[OPTIMIZED] {fname} ({mode.upper()}, {count} tensors): "
                f"{old_b / 1048576:.2f} MB -> {new_b / 1048576:.2f} MB"
            )
