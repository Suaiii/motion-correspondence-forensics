"""Verify the compact A-R5 tables locally and print a self-contained SVG."""

import csv
import hashlib
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape


DOCS = Path(__file__).resolve().parents[3] / "research/records/2026-12-04-snn-propagation/mechanism-a"


def read_table(name, receipt):
    data = (DOCS / f"AR5_{name.upper()}_20261222.csv").read_bytes()
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    seal = receipt["exports"][name]
    if len(rows) != seal["rows"] or hashlib.sha256(data).hexdigest() != seal["sha256"]:
        raise ValueError(f"Table differs from cloud export: {name}")
    return rows


def validate():
    receipt = json.loads((DOCS / "AR5_RECEIPT_20261222.json").read_text())
    points, motion, contrasts = (read_table(name, receipt) for name in ("endpoints", "motion", "contrasts"))
    fields = (("fpr", "new_fp", "corrected_fp"), ("held", "held_recovered", "held_new_fn"),
              ("seen", "seen_recovered", "seen_new_fn"))

    def key(row):
        return tuple(row[k] for k in ("panel", "seed", "train", "arm"))

    base = {(key(r), r["target_fpr"]): r for r in points if r["method"] == "D"}
    for row in points:
        if row["method"] != "aligned":
            continue
        old = base[key(row), row["target_fpr"]]
        suffix = "_5" if row["target_fpr"] == "0.05" else "_1"
        for metric in ("raw_mae", "mean_displacement"):
            bins = [x for x in motion if key(x) == key(row) and x["metric"] == metric]
            for role, plus, minus in fields:
                n = sum(int(x[role + "_n"]) for x in bins)
                gain, loss = [sum(int(x[k + suffix]) for x in bins) for k in (plus, minus)]
                delta = int(row[role + "_count"]) - int(old[role + "_count"])
                if ((n, gain, loss) != (int(row["panel"]), int(row[plus]), int(row[minus]))
                        or gain - loss != delta):
                    raise ValueError(f"Motion counts do not close: {key(row)} {role}")
    return {(r["train"], r["arm"], r["metric"]): [float(r[k])*100 for k in ("point", "lo95", "hi95")]
            for r in contrasts if r["panel"] == "989" and r["family"] == "metric"}


def chart(data):
    ink, muted, teal, red = "#132e41", "#465c6c", "#006b68", "#ac4622"
    print('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 668" width="1200" height="668" '
          'role="img" aria-labelledby="title desc">')
    print('<title id="title">A-R5 对未见生成器召回的影响</title>'
          '<desc id="desc">固定阈值下两方向增益异号，等误报下 SNN 宏增益接近零。'
          '离散相对连续的增益差区间跨零。</desc>')
    print('<rect width="1200" height="668" fill="white"/>'
          '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">')

    def text(x, y, msg, size=19, color=ink, bold=False, anchor="start"):
        print(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" '
              f'fill="{color}" text-anchor="{anchor}">{escape(msg)}</text>')

    def line(x, y, end_x, end_y, color, width=1):
        print(f'<line x1="{x}" x2="{end_x}" y1="{y}" y2="{end_y}" stroke="{color}" '
              f'stroke-width="{width}" stroke-linecap="round"/>')

    def marker(x, y, color, solid):
        if solid:
            print(f'<circle cx="{x}" cy="{y}" r="7" fill="{color}"/>')
        else:
            print(f'<rect x="{x-6}" y="{y-6}" width="12" height="12" fill="white" '
                  f'stroke="{color}" stroke-width="3"/>')

    def scale(x):
        return round(554 + 50*x, 2)

    def number(x):
        return f"{x:+.2f}".replace("-", "−")

    text(37, 50, "A-R5 在等误报下的 SNN 未见宏召回增益接近零", 31, bold=True)
    text(37, 87, "989 个开发祖先  ·  三个种子  ·  对齐减同格  ·  单位为百分点", 19, muted)
    marker(755, 79, teal, True)
    text(773, 86, "冻结阈值", 19, teal, True)
    marker(929, 79, red, False)
    text(948, 86, "等 5% 误报", 19, red, True)
    line(36, 112, 1164, 112, "#bbc8cf")
    text(37, 146, "模型与方向", 18, muted, True)
    text(903, 146, "增益和配对 95% 区间", 18, muted, True)
    print('<rect x="26" y="336" width="1148" height="86" fill="#eef6f5"/>')
    for tick in range(-6, 7, 2):
        line(scale(tick), 165, scale(tick), 594, "#8496a0" if not tick else "#d8e0e4", 2 if not tick else 1)
        text(scale(tick), 146, f"{tick:+d}".replace("-", "−") if tick else "0", 17, muted, anchor="middle")
    rows = (("SNN    H → W", "H", "i1d1"), ("SNN    W → H", "W", "i1d1"),
            ("SNN    双向平均", "macro", "i1d1"), ("连续    双向平均", "macro", "i1d0"),
            ("离散增益减连续增益", "macro", "discrete_excess"))
    for i, (name, d, arm) in enumerate(rows):
        y = 207 + i*86
        text(37, y+7, name, 19, bold=(i == 2))
        for k, offset, color in (("0.05|fixed|held", -15, teal), ("equal5|held", 15, red)):
            value, lo, hi = data[d, arm, k]
            line(scale(lo), y+offset, scale(hi), y+offset, color, 3)
            marker(scale(value), y+offset, color, offset < 0)
            text(903, y+offset+6, f"{number(value)}   [{number(lo)}, {number(hi)}]", 19, color, i == 2)
    line(36, 602, 1164, 602, "#bbc8cf")
    text(37, 641, "H 为 HunyuanVideo，W 为 Wan2.1。箭头从训练源指向未见源。等误报结果仅作开发诊断。", 18, muted)
    print("</g></svg>")


if __name__ == "__main__":
    chart(validate())
