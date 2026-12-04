"""Tom tat so lieu thuc te cua cac split hq (face + audio)."""
import pandas as pd

for mod, pre in [("face", "face_hq"), ("audio", "audio_wav_hq")]:
    print(f"=== {mod} ===")
    spk_all = {}
    for s in ["train", "val", "test"]:
        d = pd.read_csv(f"data/splits/{pre}_{s}.csv")
        spk = set(d["speaker"].dropna().astype(str)) if "speaker" in d.columns else set()
        spk_all[s] = spk
        naug = int(d["quality"].astype(str).str.contains("aug").sum())
        print(f"  {s}: {len(d)} mau | speaker={len(spk)} | aug={naug} | "
              f"real={len(d)-naug}")
    if spk_all["train"] and spk_all["val"]:
        print(f"  giao nhau train/val={len(spk_all['train'] & spk_all['val'])}, "
              f"train/test={len(spk_all['train'] & spk_all['test'])}, "
              f"val/test={len(spk_all['val'] & spk_all['test'])}")
    print()
