"""Slide 4.2: speedup to FP16 vs allowed WER growth, test (800 records), from slide_table.md "Что запускать".

Run from bench/: python budget_curve.py  ->  results/final/budget_curve.png
Points are the budget picks in that table (bench/results/final); edit both together.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUDGETS = [0, 0.5, 1, 2, 4]
# (label, colour, [(speedup, config) per budget]); budget 0: nothing passes anywhere -> FP16, labelled once
SERIES = [
    ("Xeon, WER Xeon", "#257de0", [(1.00, "FP16"), (6.82, "xeon_enc2_C4"), (6.82, ""), (6.96, "gptq16"), (6.96, "")]),
    ("Xeon, WER A100", "#00b894", [(1.00, ""), (4.77, "q8_0"), (6.31, "xeon_head_C4"), (6.82, "xeon_enc2_C4"),
                                   (6.96, "gptq16")]),
    ("A100", "#f47230", [(1.00, ""), (1.13, "FP16 + окно"), (1.13, ""), (1.13, ""), (1.13, "")]),
]

fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#9c9c9c")
ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
x = range(len(BUDGETS))
for (name, color, pts), dy in zip(SERIES, (10, -16, 8)):
    ys = [p[0] for p in pts]
    ax.step(x, ys, where="post", color=color, linewidth=2, label=name)
    ax.plot(x, ys, "o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=2)
    for i, (y, cfg) in enumerate(pts):
        if cfg:  # label only where the pick changes
            ax.annotate(f"{cfg}\n{y:.2f}×".replace(".", ","), (i, y), textcoords="offset points", xytext=(4, dy),
                        fontsize=7.5, color="#333333", va="bottom" if dy > 0 else "top")
ax.set_xticks(list(x), [f"{b:+g}".replace(".", ",") if b else "0" for b in BUDGETS])
ax.set_xlabel("Допустимый рост WER на каждом корпусе, п.п.", color="#333333")
ax.set_ylabel("Ускорение к FP16", color="#333333")
ax.set_ylim(0, 8)
ax.tick_params(colors="#555555")
ax.set_title("Whisper Small: скорость при бюджете WER (test, 800 записей)", loc="left", fontsize=11, color="#111111")
ax.legend(frameon=False, loc="center right", fontsize=8.5)
fig.text(0.01, 0.01, "Xeon Gold 6338, 4 ядра; кроме m3_enc1_C4 ускорение — произведение двух парных замеров.\n"
         "При бюджетах +0,5…+2 у всех точек Xeon верхняя граница CI на RU выше бюджета.", fontsize=6.5, color="#666666")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig("results/final/budget_curve.png")
