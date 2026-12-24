"""Kiem tra report.html: placeholder, so anh/audio nhung, so lieu khop, offline."""
from pathlib import Path
import re

p = Path("results/eda/report.html")
h = p.read_text(encoding="utf-8")

print("kich thuoc:", round(len(h) / 1e6, 2), "MB")
print("con placeholder __BODY__:", "__BODY__" in h)
print("so anh base64:", h.count("data:image/jpeg;base64,"))
print("so audio base64:", h.count("data:audio/wav;base64,"))
print("dung tai nguyen ngoai (http):", ("http://" in h) or ("https://" in h))

print("\nso lieu kiem tra:")
for kw in ["7.257", "4.961", "4.946", "70.000", "191", "42", "35",
           "proxy", "F1-macro", "excited", "disgust", "82", "63"]:
    print(f"  {kw:12s}: {'co' if kw in h else 'THIEU'}")

# dem so dong cua cac bang phan bo
tables = re.findall(r"<h3>(.*?)</h3><table>", h)
print("\nso bang phan bo:", len(tables))
for t in tables:
    print("  -", t)

# so the h1/h2
print("\nh1:", h.count("<h1>"), "h2:", h.count("<h2>"), "figure:", h.count("<figure>"))
