"""Rebuild the retrospective test figure from the saved final runs, without inference."""
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FINAL = Path(__file__).resolve().parent / "results" / "final"
BUDGETS = (0, 0.5, 1, 2, 4)
ANCHOR = "m3_enc1_C4+gptq"


def load_run(folder):
    times = Counter()
    with (folder / "runs.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            times[row["variant"]] += float(row["wall_ms"])
    wer = {}
    with (folder / "results.csv").open() as f:
        for row in csv.DictReader(f):
            if row["subset"] != "all":
                wer.setdefault(row["variant"], {})[row["subset"]] = float(row["wer"])
    return times, wer


def finalists():
    gpu_times, gpu_wer = load_run(FINAL / "a100")
    gpu_speed = {name: gpu_times["fp16"] / time for name, time in gpu_times.items()}
    times, cpu_wer = load_run(FINAL / "xeon_fp16")
    cpu_speed = {"fp16": 1, ANCHOR: times["fp16"] / times[ANCHOR]}
    for folder in sorted(FINAL.glob("xeon_*")):
        if folder.name == "xeon_fp16":
            continue
        times, wer = load_run(folder)
        name, = set(times) - {ANCHOR}
        cpu_speed[name] = cpu_speed[ANCHOR] * times[ANCHOR] / times[name]
        cpu_wer[name] = wer[name]
    return (cpu_speed, cpu_wer), (gpu_speed, gpu_wer)


def frontier(speed, wer):
    """Minimum observed budget for each speed, filtering dominated candidates."""
    points = []
    ref = wer["fp16"]
    candidates = sorted((max(scores[s] - ref[s] for s in ref), -speed[name], name)
                        for name, scores in wer.items())
    for budget, neg_speed, name in candidates:
        if budget <= BUDGETS[-1] and (not points or -neg_speed > points[-1][1]):
            points.append((max(budget, 0), -neg_speed, name))
    return points


def main():
    fig, ax = plt.subplots(figsize=(8, 4.7), dpi=180, layout="constrained")
    for (speeds, wer), device, color in zip(finalists(), ("Xeon", "A100"), ("#007A70", "#934293")):
        points = frontier(speeds, wer)
        xs = [p[0] for p in points] + [BUDGETS[-1]]
        ys = [p[1] for p in points] + [points[-1][1]]
        ax.step(xs, ys, where="post", label=device, color=color, linewidth=2)
        previous = "fp16"
        for budget in BUDGETS:
            _, best, name = max((p for p in points if p[0] <= budget), key=lambda p: p[1])
            ax.scatter(budget, best, color=color, marker="o" if device == "Xeon" else "s", s=32, zorder=3)
            if name != previous:
                label = "FP16 + окно" if name == "fp16+gptq" else name.removesuffix("+gptq")
                value = f"{best:.2f}×".replace(".", ",")
                ax.annotate(f"{label}  {value}", (budget, best), xytext=(3, 10),
                            textcoords="offset points", color=color, fontsize=8)
            previous = name
    ax.set_xticks(BUDGETS, ["0", "+0,5", "+1", "+2", "+4"])
    ax.set(ylim=(0, 8), xlabel="Допустимый рост WER на каждом корпусе, п.п.",
           ylabel="Ускорение к FP16 с полным окном")
    ax.set_title("Финалисты на test при разных бюджетах WER", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="center right", frameon=False)
    fig.text(0.01, -0.07, "800 записей, один проход. Порог проверен по точечной оценке. У xeon_enc2_C4 верхняя граница ΔWER на RU +2,60 п.п.\n"
             "На Xeon ускорения кандидатов к FP16 рассчитаны через парный замер с картой M3 + C4.",
             fontsize=8)
    fig.savefig(FINAL / "budget_curve.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
