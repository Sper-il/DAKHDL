"""Kiem tra loader that voi num_workers > 0 (da xu ly WAV + SpecAugment).

Luon chay voi `if __name__ == "__main__"` de Windows multiprocessing spawn hoat dong.
"""
import time
import torch
from src.data.dataloaders import build_audio_loader, build_face_loader
from src.data.transforms import build_train_face_transform, build_val_face_transform
from src.data.audio_transforms import build_train_audio_transform


def main():
    print("=== AUDIO: num_workers=4, co SpecAugment ===")
    t0 = time.time()
    tl = build_audio_loader("data/splits/audio_wav_hq_train.csv", batch_size=32,
                            shuffle=True, num_workers=4,
                            transform=build_train_audio_transform())
    b = next(iter(tl))
    print(f"  mel={tuple(b['mel'].shape)} dtype={b['mel'].dtype} "
          f"labels={b['label'][:6].tolist()}")
    print(f"  thoi gian lay batch dau: {time.time() - t0:.1f}s")

    vl = build_audio_loader("data/splits/audio_wav_hq_val.csv", batch_size=32,
                            shuffle=False, num_workers=4)
    vb = next(iter(vl))
    print(f"  val mel (khong augment)={tuple(vb['mel'].shape)}")
    same = torch.equal(b["mel"], vb["mel"])
    print(f"  train vs val mel giong nhau? {same} "
          "(False = SpecAugment dang hoat dong)")

    print("\n=== FACE: num_workers=4, co augment ===")
    t0 = time.time()
    fl = build_face_loader("data/splits/face_hq_train.csv", batch_size=64,
                           shuffle=True, num_workers=4,
                           transform=build_train_face_transform())
    fb = next(iter(fl))
    print(f"  image={tuple(fb['image'].shape)} labels={fb['label'][:6].tolist()}")
    print(f"  thoi gian lay batch dau: {time.time() - t0:.1f}s")

    fv = build_face_loader("data/splits/face_hq_val.csv", batch_size=64,
                           shuffle=False, num_workers=4,
                           transform=build_val_face_transform())
    fvb = next(iter(fv))
    print(f"  val image={tuple(fvb['image'].shape)}")

    print("\nOK")


if __name__ == "__main__":
    main()
