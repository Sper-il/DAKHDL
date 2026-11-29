"""Smoke test shape cho module models."""
import pytest
import torch
from src.models.architecture import (build_model, count_parameters,
                                     FACE_VARIANTS, AUDIO_VARIANTS)
from src.models.fusion import fuse_probs


def test_fuse_probs_shape_and_norm():
    # Mat 10 lop, tieng 10 lop -> fusion 10 lop
    pf = torch.softmax(torch.randn(4, 10), dim=-1)
    pa = torch.softmax(torch.randn(4, 10), dim=-1)
    fused = fuse_probs(pf, pa, 0.5, 0.5)
    assert tuple(fused.shape) == (4, 10)
    assert torch.allclose(fused.sum(dim=-1), torch.ones(4), atol=1e-5)


def test_fuse_probs_backward_compat_7_classes():
    # Checkpoint 7 lop cu -> fusion phai cat ve 7 lop chung
    pf = torch.softmax(torch.randn(2, 7), dim=-1)
    pa = torch.softmax(torch.randn(2, 10), dim=-1)
    fused = fuse_probs(pf, pa, 0.5, 0.5)
    assert tuple(fused.shape) == (2, 7)
    assert torch.allclose(fused.sum(dim=-1), torch.ones(2), atol=1e-5)


def test_fuse_probs_same_shape():
    pf = torch.softmax(torch.randn(2, 10), dim=-1)
    pa = torch.softmax(torch.randn(2, 10), dim=-1)
    fused = fuse_probs(pf, pa, 0.5, 0.5)
    assert tuple(fused.shape) == (2, 10)


def test_face_cnn_forward_shape():
    model = build_model("face", num_classes=10, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 48, 48))
    assert tuple(out.shape) == (2, 10)


def test_audio_cnn_forward_shape():
    model = build_model("audio", num_classes=10)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 128, 128))
    assert tuple(out.shape) == (2, 10)


# --- Viet moi: forward cho tung variant ---

@pytest.mark.parametrize("variant", FACE_VARIANTS)
def test_face_variant_forward_shape(variant):
    model = build_model("face", variant=variant, num_classes=10, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 48, 48))
    assert tuple(out.shape) == (2, 10)
    assert count_parameters(model) > 0


@pytest.mark.parametrize("variant", AUDIO_VARIANTS)
def test_audio_variant_forward_shape(variant):
    model = build_model("audio", variant=variant, num_classes=10)
    model.eval()
    x = torch.randn(2, 16000) if "wav2vec" in variant \
        else torch.randn(2, 1, 128, 128)
    with torch.no_grad():
        out = model(x)
    assert tuple(out.shape) == (2, 10)
    assert count_parameters(model) > 0


def test_unknown_variant_raises():
    with pytest.raises(ValueError):
        build_model("face", variant="khong_ton_tai", num_classes=10)
    with pytest.raises(ValueError):
        build_model("audio", variant="khong_ton_tai", num_classes=10)


def test_raw_waveform_variants_registry():
    from src.models.architecture import RAW_WAVEFORM_VARIANTS
    assert "wav2vec2_base" in RAW_WAVEFORM_VARIANTS
    assert "cnn_mel_4blocks" not in RAW_WAVEFORM_VARIANTS
