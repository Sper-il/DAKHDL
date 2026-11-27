"""Chuyen manifest EmoFI-MEAD (MEAD_v23/train|val|test.txt) sang chuan 10 lop project.

Doc: MEAD_v23/{train,val,test}.txt dang `UID|SPEAKER|{phonemes}|text`
UID dang SPEAKER_emotion_levelL_NNN. Map 6 cam xuc MEAD -> thang 10 lop:
angry->0, fear->2, happy->3, sad->4, surprised->5, neutral->6.
Giu them cot intensity (1-3), face_emb, mel, wav goc de dung sau.
Chay: python -m src.data.make_mead_splits
Sinh: data/splits/mead_audio_{train,val,test}.csv
"""
from __future__ import annotations
from pathlib import Path
import re

MEAD10 = {"angry": 0, "fear": 2, "happy": 3, "sad": 4, "surprised": 5, "neutral": 6}
PAT = re.compile(r"^(M\d+|W\d+)_(\w+)_level(\d)_(\d+)$")

def main():
    root = Path("data/MEAD/MEAD_v23")
    corpus = Path("data/MEAD_corpus/MEAD_processed")
    out_dir = Path("data/splits")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ["train", "val", "test"]:
        rows = ["filepath,speaker,label,source,intensity,face_emb,mel_path,uid"]
        n_skip = 0
        for line in (root / f"{name}.txt").read_text(encoding="utf-8").splitlines():
            parts = line.split("|")
            if len(parts) < 2:
                n_skip += 1
                continue
            uid, spk = parts[0].strip(), parts[1].strip()
            m = PAT.match(uid)
            if not m:
                n_skip += 1
                continue
            _, emo, lvl, _ = m.groups()
            if emo not in MEAD10:
                n_skip += 1
                continue
            label = MEAD10[emo]
            wav = corpus / f"{uid}.wav"
            mel = root / "mel" / f"{spk}-mel-{uid}.npy"
            face_emb = root / "face_emb_cache" / f"{uid}.pt"
            rows.append(f"{wav.as_posix()},{spk},{label},mead,{lvl},{face_emb.as_posix()},{mel.as_posix()},{uid}")
        out = out_dir / f"mead_audio_{name}.csv"
        out.write_text("\n".join(rows), encoding="utf-8")
        print(f"[mead] {name}: {len(rows)-1} dong -> {out} (bo qua {n_skip})")

if __name__ == "__main__":
    main()
