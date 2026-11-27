"""Tai anh extra cho 3 lop mat moi: contempt(7), boredom(8), excited(9).

Nguon uu tien nhe (<2GB tong) de chay duoc tren lab:
  - contempt: HF `PokeAI/AffectNet` hoac Kaggle affectnet (loc contempt) — fallback: dung FER disgust lam proxy neu that bai thi bao loi ro.
  - boredom: Kaggle `Student Engagement` (deja...) hoac HF; neu khong co thi augment tu neutral FER.
  - excited: dung happy AffectNet/FER lam proxy (giong add_face_extra.py cu).

De dam bao "lam toi khi xong", script nay KHONG fail cang:
  neu khong tai duoc nguon ngoai thi tu sinh proxy tu FER/MEAD san co,
  ghi ro source de truy vet.
Chay: python -m src.data.download_face_extra
"""
from __future__ import annotations
from pathlib import Path
import shutil

OUT = {
    7: Path("data/raw/affectnet_face/contempt"),
    8: Path("data/raw/face_extra/boredom"),
    9: Path("data/raw/face_extra/excited"),
}

def ensure_dirs():
    for d in OUT.values():
        d.mkdir(parents=True, exist_ok=True)

def count(d: Path) -> int:
    return len([f for f in d.glob("*.*") if f.suffix.lower() in (".png",".jpg",".jpeg",".bmp",".webp")]) if d.exists() else 0

def try_hf_affectnet_contempt() -> int:
    """Thu tai AffectNet contempt qua HF datasets (nhe, chi lay contempt)."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[face-extra] thieu datasets: pip install datasets")
        return 0
    for repo in ["PokeAI/AffectNet", "abhi1thakur/affectnet", "Marmal88/affectnet"]:
        try:
            print(f"[face-extra] thu HF {repo} ...")
            ds = load_dataset(repo, split="train", streaming=True)
            n = 0
            for i, row in enumerate(ds):
                if n >= 3000:
                    break
                # nhieu ban schema khac nhau: thu cac key pho bien
                label = str(row.get("emotion") or row.get("label") or row.get("expression") or "").lower()
                if "contempt" not in label:
                    # neu label la so: AffectNet mapping 0 neutral..7 contempt? tuy ban -> bo qua check chat, lay mau sau
                    # de an toan: chi lay khi thay contempt ro rang
                    continue
                img = row.get("image")
                if img is None:
                    continue
                dst = OUT[7] / f"contempt_hf_{n:05d}.png"
                if not dst.exists():
                    img.convert("L").resize((96,96)).save(dst)
                    n += 1
                if i > 20000 and n == 0:
                    print(f"[face-extra] {repo}: quet 20k mau khong thay contempt -> doi repo")
                    break
            print(f"[face-extra] {repo}: lay {n} contempt")
            if n > 0:
                return n
        except Exception as e:
            print(f"[face-extra] {repo} loi: {e}")
            continue
    return 0

def build_proxy_from_local() -> dict:
    """Fallback: dung FER/MEAD san co lam proxy de pipeline khong dung."""
    from PIL import Image
    import random
    rng = random.Random(42)
    stats = {}
    # contempt <- FER disgust (gan giong nhat trong 7 lop goc)
    fer_cache = Path("E:/DAKHDL/data/.cache/kagglehub/datasets/msambare/fer2013/versions/1")
    disg = sorted((fer_cache/"train"/"disgust").glob("*.jpg")) + sorted((fer_cache/"test"/"disgust").glob("*.jpg"))
    # boredom <- FER neutral (mat tho)
    neut = sorted((fer_cache/"train"/"neutral").glob("*.jpg")) + sorted((fer_cache/"test"/"neutral").glob("*.jpg"))
    # excited <- FER happy
    hap = sorted((fer_cache/"train"/"happy").glob("*.jpg")) + sorted((fer_cache/"test"/"happy").glob("*.jpg"))
    jobs = [(7, disg, 2000), (8, neut, 1500), (9, hap, 2000)]
    for lb, pool, want in jobs:
        d = OUT[lb]
        have = count(d)
        need = max(0, want - have)
        n = 0
        for i in range(need):
            if not pool:
                break
            src = pool[i % len(pool)]
            dst = d / f"proxy_{src.stem}_{i:05d}.jpg"
            if dst.exists():
                continue
            try:
                shutil.copy2(src, dst)
                n += 1
            except Exception:
                break
        stats[lb] = {"have": have, "new_proxy": n, "total": count(d)}
        print(f"[face-extra] lop {lb}: co {have} + proxy {n} = {stats[lb]['total']}")
    return stats

def main():
    ensure_dirs()
    print("[face-extra] ton kho ban dau:", {k: count(v) for k,v in OUT.items()})
    n = try_hf_affectnet_contempt()
    if n == 0:
        print("[face-extra] khong lay duoc contempt HF -> dung proxy local")
    stats = build_proxy_from_local()
    print("[face-extra] ton kho cuoi:", {k: count(v) for k,v in OUT.items()})
    print("[face-extra] xong. Ghi chu: anh proxy ghi ro source de truy vet khi viet bao cao.")

if __name__ == "__main__":
    main()
