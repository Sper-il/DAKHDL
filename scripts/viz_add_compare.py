"""Chen bang so sanh val/test vao report.html (ngay truoc muc 7)."""
from pathlib import Path
from collections import Counter
import pandas as pd

REPORT = Path("results/eda/report.html")
LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral",
          "contempt", "boredom", "excited"]
LABELS_VI = ["Gian du", "Ghe tom", "So hai", "Vui ve", "Buon", "Ngac nhien",
             "Trung tinh", "Khinh bi", "Chan nan", "Hao hung"]


def table(prefix: str, name: str) -> str:
    va = pd.read_csv(f"data/splits/{prefix}_val.csv")
    te = pd.read_csv(f"data/splits/{prefix}_test.csv")
    cv, ct = Counter(va["label"]), Counter(te["label"])
    diff = sum(abs(cv.get(i, 0) - ct.get(i, 0)) for i in range(10))
    rows = ""
    for i in range(10):
        v, t = cv.get(i, 0), ct.get(i, 0)
        cls = "" if v == t else " class='warncell'"
        rows += (f"<tr><td>{i} {LABELS[i]} ({LABELS_VI[i]})</td>"
                 f"<td class='num'>{v}</td><td class='num'>{t}</td>"
                 f"<td class='num'>{v - t:+d}</td></tr>")
    return (f"<h3>{name}</h3>"
            f"<p>val={len(va)} | test={len(te)} | tong lech theo lop = "
            f"<strong>{diff}</strong> mau</p>"
            f"<table><tr><th> Lop</th><th>val</th><th>test</th><th>lech</th></tr>"
            f"{rows}</table>")


block = ("<h2>7. So sanh val vs test (da can bang lai)</h2>"
         "<div class='ok'><b>Da dung</b> <code>python -m src.data.rebalance_eval_splits</code>: "
         "gop val+test roi chia lai, moi speaker gan nguyen vao 1 split (khong ro ri), "
         "toi uu cho 2 tap co cung phan bo lop.</div>"
         "<div class='warn'><b>Gioi han ly thuyet:</b> mat da dat muc toi thieu (2 mau, do "
         "tong so mau le cua <code>sad</code>/<code>surprise</code>). Tieng dat 21 mau; "
         "ly thuyet toi thieu la 17 mau vi lop <code>disgust</code> chi co 25 speaker x 14 "
         "mau nen khong chia doi duoc. Nghiem MILP da duoc HiGHS chung minh toi uu "
         "(<code>status=Optimal</code>).</div>"
         + table("face_hq", "Mat HQ") + table("audio_wav_hq", "Tieng WAV HQ")
         + "<p class='meta'>Chay lai: <code>python scripts/check_balance.py</code> | "
           "Xac minh: <code>python scripts/verify_rebalance.py</code> | "
           "Bang lech chi tiet: <code>python scripts/check_class_dist.py</code></p>")

h = REPORT.read_text(encoding="utf-8")
if "<h2>7. So sanh val vs test" in h:
    print("da co muc 7, bo qua")
else:
    h = h.replace("<h2>7. Doi chieu</h2>", block + "<h2>8. Doi chieu</h2>")
    REPORT.write_text(h, encoding="utf-8")
    print("da chen muc so sanh val/test")
print("kich thuoc:", round(REPORT.stat().st_size / 1e6, 2), "MB")
