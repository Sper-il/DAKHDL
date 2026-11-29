"""Render bao cao EDA offline results/eda/report.html tu bo data HQ hien tai.

Chay: python scripts/viz_report.py
Input: data/splits/{face_hq,audio_wav_hq}_{train,val,test}.csv + results/eda/*.png|*.wav
Output: results/eda/report.html (mot file duy nhất, offline 100%, anh/audio nhung base64)
"""
from __future__ import annotations
import html
import json
from pathlib import Path

import pandas as pd

from viz_common import (LABELS, LABELS_VI, audio_b64, counts_by_label, img_b64,
                        load_split, quality_counts, source_counts)

EDA = Path("results/eda")
OUT = EDA / "report.html"
TPL = Path("templates/report.html")

SETS = {"face": "face_hq", "audio": "audio_wav_hq"}


def dist_table(title: str, df: pd.DataFrame, extra: str = "") -> str:
    cnt = counts_by_label(df)
    total = len(df)
    rows = ""
    for i in range(10):
        c = cnt[i]
        pct = 100.0 * c / total if total else 0
        rows += (f"<tr><td class='num'>{i}</td><td>{LABELS[i]}</td><td>{LABELS_VI[i]}</td>"
                 f"<td class='num'>{c}</td><td class='num'>{pct:.1f}%</td></tr>")
    head = (f"<h3>{title} (n={total})</h3><table><tr><th>ID</th><th>Nhan</th>"
            "<th>Tieng Viet</th><th>So mau</th><th>Ti le</th></tr>" + rows + "</table>")
    return head + extra


def quality_note(df: pd.DataFrame) -> str:
    q = quality_counts(df)
    if not q:
        return ""
    parts = ", ".join(f"{k}: {v}" for k, v in sorted(q.items()))
    return f"<p class='meta'>Chat luong mau: {parts}</p>"


def source_note(df: pd.DataFrame) -> str:
    s = source_counts(df)
    if not s:
        return ""
    badges = " ".join(f"<span class='badge'>{k}: {v}</span>" for k, v in sorted(s.items()))
    return f"<p class='meta'>Nguon: {badges}</p>"


def fig(name: str, caption: str) -> str:
    p = EDA / name
    if not p.exists():
        return f"<p>Thieu {name}</p>"
    return (f"<figure>{img_b64(p, max_side=800)}"
            f"<figcaption>{html.escape(caption)}</figcaption></figure>")


def gallery() -> str:
    cards = ""
    for i in range(10):
        fp = EDA / f"face_emotion_{i}_{LABELS[i]}.png"
        mp = EDA / f"mel_emotion_{i}_{LABELS[i]}.png"
        ap = EDA / f"audio_emotion_{i}_{LABELS[i]}.wav"
        face = img_b64(fp, 300) if fp.exists() else "<p>Khong co anh mat</p>"
        mel = img_b64(mp, 600) if mp.exists() else "<p>Thieu mel</p>"
        aud = audio_b64(ap) if ap.exists() else "<p>Thieu wav</p>"
        cards += (
            f"<div class='card'><h4>{i} &mdash; {LABELS_VI[i]} ({LABELS[i]})</h4>"
            f"<div class='face'>{face}</div><div class='mel'>{mel}</div>"
            f"<div class='aud'>{aud}<br><code>{ap.name}</code></div></div>"
        )
    return f"<div class='samples'>{cards}</div>"


def speaker_table() -> str:
    rows = ""
    tr = load_split("audio_wav_hq", "train")
    va = load_split("audio_wav_hq", "val")
    te = load_split("audio_wav_hq", "test")
    s_tr = set(tr["speaker"].dropna().astype(str))
    s_va = set(va["speaker"].dropna().astype(str))
    s_te = set(te["speaker"].dropna().astype(str))
    for name, df, s in (("train", tr, s_tr), ("val", va, s_va), ("test", te, s_te)):
        rows += f"<tr><td>{name}</td><td class='num'>{len(s)}</td><td class='num'>{len(df)}</td></tr>"
    leak = len(s_tr & s_va) + len(s_tr & s_te) + len(s_va & s_te)
    verdict = ("<span class='pass'>KHONG RO RI</span>" if leak == 0
               else f"<span class='fail'>RO RI {leak} speaker</span>")
    return (f"<table><tr><th>Split</th><th>So speaker</th><th>So luong</th></tr>{rows}</table>"
            f"<p>Giao nhau giua train/val/test: {verdict} (split theo speaker, seed 42).</p>")


def main():
    EDA.mkdir(parents=True, exist_ok=True)
    parts = []

    parts.append("<h1>Bao cao phan tich du lieu (EDA) - Emotion Fusion</h1>")
    parts.append(
        "<p class='meta'>Nguon du lieu: <code>data/splits/face_hq_*.csv</code> + "
        "<code>data/splits/audio_wav_hq_*.csv</code> | Seed 42 | "
        "Backend audio: WAV 16 kHz mono 4 giay (train truc tiep tu waveform)</p>"
    )

    parts.append("<h2>1. Tom tat</h2>")
    parts.append(
        "<table><tr><th>Hang muc</th><th>Gia tri</th></tr>"
        "<tr><td>Bai toan</td><td>Nhan dien 10 cam xuc tu anh mat + giong noi (late fusion)</td></tr>"
        "<tr><td>Input</td><td>Anh xam 48x48 <code>[1,48,48]</code> + mel 128x128 <code>[1,128,128]</code></td></tr>"
        "<tr><td>Output</td><td>Nhan cam xuc 0-9 + xac suat fusion</td></tr>"
        "<tr><td>Split tieng</td><td>Theo speaker (train 191 / val 42 / test 35, khong trung)</td></tr>"
        "<tr><td>Quy tac</td><td>Val/test chi dung ban REAL, khong augment offline</td></tr>"
        "</table>"
    )

    parts.append("<h2>2. Nhanh mat</h2>")
    parts.append(
        "<div class='warn'><b>Phat hien chinh:</b> val/test mat chi co <b>7.257</b> mau that "
        "(khong con ban augment). Phan bo lop lech nhau nhieu vi nguyen ban that khac nhau: "
        "<code>disgust</code> chi 82 mau, <code>boredom</code> 225 mau. "
        "3 lop <code>contempt/boredom/excited</code> van la <b>proxy</b> (copy tu "
        "<code>disgust/neutral/happy</code>) nen khong phai ground truth sach.</div>"
    )
    for split in ("train", "val", "test"):
        df = load_split("face_hq", split)
        parts.append(dist_table(f"Mat {split} (HQ)", df, quality_note(df) + source_note(df)))
    parts.append(f"<div class='grid'>{fig('face_train_dist.png', 'Phan bo mat train')}"
                 f"{fig('face_val_dist.png', 'Phan bo mat val')}"
                 f"{fig('face_test_dist.png', 'Phan bo mat test')}"
                 f"{fig('face_sample.png', 'Anh mat mau train')}</div>")

    parts.append("<h2>3. Nhanh tieng (WAV 16 kHz)</h2>")
    parts.append(
        "<div class='warn'><b>Phat hien chinh:</b> bo WAV gom 79.907 file (train 70.000 + "
        "val 4.961 + test 4.946), chuan hoa 16 kHz mono 4 giay. Train du 7.000/lop bang "
        "augment waveform (gain, time-shift, nhieu, polarity). Val/test chi ban real: "
        "val 4.961, test 4.946. Lop nho nhat o test la <code>excited</code> chi 63 mau.</div>"
    )
    for split in ("train", "val", "test"):
        df = load_split("audio_wav_hq", split)
        parts.append(dist_table(f"Tieng {split} (HQ WAV)", df, quality_note(df) + source_note(df)))
    parts.append(speaker_table())
    parts.append(f"<div class='grid'>{fig('audio_train_dist.png', 'Phan bo tieng train')}"
                 f"{fig('audio_val_dist.png', 'Phan bo tieng val')}"
                 f"{fig('audio_test_dist.png', 'Phan bo tieng test')}</div>")

    parts.append("<h2>4. Mau minh hoa 10 cam xuc</h2>")
    parts.append(
        "<p>Mo the: anh mat 48x48 + Mel-spectrogram + trinh phat am thanh nhung truc tiep "
        "trong file HTML (mo offline van nghe duoc).</p>"
    )
    parts.append(gallery())

    parts.append("<h2>5. Ket luan cho huan luyen</h2>")
    parts.append(
        "<ul>"
        "<li>Mat: weighted cross-entropy + Albumentations (lat ngang, xoay), theo doi <code>val_f1_macro</code>.</li>"
        "<li>Tieng: giu split theo speaker, dung SpecAugment (che thoi gian/tan so), theo doi F1 tung lop.</li>"
        "<li>Train da can bang 7.000/lop nen class weight = 1.0; eval dung F1-macro vi val/test lech lop that.</li>"
        "<li>Luon bao cao them F1 tren 7 lop goc de danh gia that, vi 3 lop con la proxy.</li>"
        "</ul>"
    )

    parts.append("<h2>6. Limitations va Next steps</h2>")
    parts.append("<h3>Limitations</h3><ul>"
                 "<li>3 lop mat (contempt/boredom/excited) la proxy tu cam xuc khac.</li>"
                 "<li>Val/test lech lop nhieu: disgust 82 mau, excited test 50 mau -> F1 tung lop phai can than.</li>"
                 "<li>Mot phan mau train la augment offline, co the dua gan bien thuc te.</li>"
                 "</ul>")
    parts.append("<h3>Next steps</h3><ul>"
                 "<li>Train lai 2 nhanh tren bo HQ va bao cao F1-macro tren val/test real.</li>"
                 "<li>Tim nguon that cho contempt/boredom/excited mat de loai bo nhan proxy.</li>"
                 "<li>Them mau that cho lop hiem (disgust, boredom, excited).</li>"
                 "</ul>")

    parts.append("<h2>7. Doi chieu</h2>")
    parts.append(
        "<p class='meta'>Sinh boi <code>scripts/viz_report.py</code> (render) + "
        "<code>scripts/viz_plots.py</code> (bieu do) | Du lieu: <code>data/splits/</code> | "
        "Kiem tra lai: <code>python scripts/verify_final.py</code></p>"
    )

    body = "\n".join(parts)
    tpl = TPL.read_text(encoding="utf-8")
    out = tpl.replace("__TITLE__", "Bao cao EDA - Emotion Fusion")
    out = out.replace("__BODY__", body)
    OUT.write_text(out, encoding="utf-8")
    print(f"[viz] wrote {OUT} ({OUT.stat().st_size/1e6:.2f} MB)")

    summary = {"generated": "scripts/viz_report.py", "output": str(OUT),
               "size_mb": round(OUT.stat().st_size / 1e6, 2)}
    (EDA / "report_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
