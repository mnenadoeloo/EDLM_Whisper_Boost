"""Step 3 of team-benchmark-plan.md from existing dev runs: fastest configuration per WER budget and device.

Run from bench/: python budget.py > results/budget.md
Inputs are the single-run dev tables (results.csv + predictions.tsv). Speedup and ΔWER are taken against the
fp16 run of the same results directory; a winner that is also in the test run gets its test numbers.
"""
import csv, sys
from pathlib import Path

import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calib"))
import evaluate as ev  # noqa: E402  counts, rate, bootstrap_diff

BUDGETS = [0, 0.5, 1, 2, 4]
TOL = 0.05  # speed differences below 5% are shown as ties: the A100 paired run spread was 0.94-1.04x
# (title, speed dirs, WER dirs or None = same, test dir, test WER dir or None, memory column)
DEVICES = [
    ("Xeon Gold 6338, 4 ядра", ["results/cpu"], None, "results/test/cpu", None, "peak_rss_mb"),
    ("Xeon Gold 6338: скорость Xeon, WER с A100 dev (500 / 150 / 150 записей)", ["results/cpu"],
     ["results/gpu_fallback"], "results/test/cpu", "results/test/gpu_fallback", "peak_rss_mb"),
    ("NVIDIA A100", ["results/gpu_fallback", "results/combos"], None, "results/test/gpu_fallback", None, "peak_vram_mb"),
]
PAIRS = {  # GPTQ on a fixed map, full window: (directory, RTN model, GPTQ model)
    "Xeon": ("results/cpu", "q4_0", "gptq64"),  # no m3_enc1_g64 on CPU dev; uniform Q4 map instead
    "A100": ("results/combos", "m3_enc1", "m3_enc1_g64"),
}


class Run:
    """One results directory: per-model metrics against its own fp16."""

    def __init__(self, d):
        self.rows = {}
        for r in csv.DictReader(open(f"{d}/results.csv")):
            self.rows.setdefault(r["model"], {})[r["subset"]] = r
        self.subsets = sorted(self.rows["fp16"])
        self.text = {}
        for r in csv.DictReader(open(f"{d}/predictions.tsv"), delimiter="\t"):
            self.text.setdefault((r["subset"], r["model"]), {})[r["id"]] = (r["ref_norm"], r["hyp_norm"])
        self.words = {}

    def counts(self, model, s):
        if (model, s) not in self.words:
            ids = sorted(self.text[s, "fp16"])
            t = self.text[s, model]
            assert sorted(t) == ids, (model, s)  # paired CI needs the same files
            self.words[model, s] = ev.counts([t[i][0] for i in ids], [t[i][1] for i in ids], jiwer.process_words)
        return self.words[model, s]

    def time(self, model):
        return sum(float(r["rtf"]) * float(r["audio_s"]) for r in self.rows[model].values())

    def metrics(self, model, mem_col, wer=None):
        """Speed and memory from this run; ΔWER from `wer` (another run on the same weights) if given."""
        w = wer or self
        dw = {s: ev.rate(w.counts(model, s)) - ev.rate(w.counts("fp16", s)) for s in w.subsets}
        ci = {s: ev.bootstrap_diff(w.counts("fp16", s), w.counts(model, s)) for s in w.subsets}
        mem = max(float(r[mem_col] or 0) for r in self.rows[model].values())
        return dict(model=model, speedup=self.time("fp16") / self.time(model), dwer=dw, ci=ci, mem=mem,
                    mb=float(next(iter(self.rows[model].values()))["model_mb"]))


def select(cands, budget):
    """Fastest candidate whose ΔWER point estimate fits the budget on every subset, plus near-ties."""
    ok = [c for c in cands if all(v <= budget + 1e-9 for v in c["dwer"].values())]
    if not ok:
        return None, []
    best = max(ok, key=lambda c: c["speedup"])
    ties = [c for c in ok if c is not best and c["speedup"] >= best["speedup"] / (1 + TOL)]
    return best, sorted(ties, key=lambda c: -c["speedup"])


def self_check():
    c = lambda m, sp, w: dict(model=m, speedup=sp, dwer={"a": w, "b": 0.0})
    cands = [c("fp16", 1.0, 0.0), c("x", 2.0, 0.4), c("y", 1.95, 0.0), c("z", 3.0, 1.5)]
    assert select(cands, 0)[0]["model"] == "y"
    best, ties = select(cands, 0.5)
    assert best["model"] == "x" and [t["model"] for t in ties] == ["y"]
    assert select(cands, 2)[0]["model"] == "z"
    assert select([c("q", 1.0, 0.1)], 0) == (None, [])


def fmt_dwer(m, subsets, budget=None):
    out = []
    for s in subsets:
        lo, hi = m["ci"][s]
        flag = "†" if budget is not None and hi > budget else ""
        out.append(f'{m["dwer"][s]:+.2f} [{lo:+.1f}; {hi:+.1f}]{flag}')
    return " / ".join(out)


def main():
    self_check()
    print("# Выбор конфигурации под бюджет WER по готовым dev-прогонам\n")
    print("Сделано скриптом `bench/budget.py` без новых замеров. Кандидат проходит бюджет, если ΔWER к FP16 "
          "(точечная оценка, п.п.) не выше бюджета на каждом корпусе отдельно. Среди прошедших берётся минимальное "
          "общее время = максимальное ускорение к FP16 того же прогона. В скобках — парный 95% bootstrap-интервал; "
          "† — точечная оценка проходит, а верхняя граница интервала выше бюджета. «Почти так же быстро» — "
          f"кандидаты в пределах {TOL:.0%} по скорости.\n")
    print("Ограничения: dev — один прогон старым оценщиком (`whisper-cli`, процесс на группу окна, время включает "
          "загрузку модели, поэтому на Xeon ускорение от весов завышено примерно на 12%: Q4_0 1,66× против 1,46× в парном "
          "замере `paired/xeon_weights`, окна — наоборот, 2,95× против 3,05×); на Xeon — 50 записей на корпус, интервалы WER около ±5 п.п. на RU; "
          "комбинации карт с донорами (`*_C4`, `*_g64` …) на Xeon на dev не замерялись и в выбор не входят.\n")
    for name, dev_dirs, wer_dirs, test_dir, test_wer_dir, mem_col in DEVICES:
        runs = [Run(d) for d in dev_dirs]
        wers = [Run(d) for d in wer_dirs] if wer_dirs else [None] * len(runs)
        cands, seen = [], set()
        for d, run, w in zip(dev_dirs, runs, wers):
            for m in run.rows:
                if m not in seen and (w is None or m in w.rows):
                    seen.add(m)
                    cands.append(run.metrics(m, mem_col, w))
        subsets = (wers[0] or runs[0]).subsets
        mem_name = "RAM" if "rss" in mem_col else "VRAM"
        test = Run(test_dir)
        test_wer = Run(test_wer_dir) if test_wer_dir else test
        src = ", ".join(f"`{d}`" for d in dev_dirs) + (f"; WER — {', '.join(f'`{d}`' for d in wer_dirs)}" if wer_dirs else "")
        print(f"## {name}\n\nДанные: {src} — {len(cands)} конфигураций; "
              f"ΔWER по {' / '.join(subsets)}.\n")
        print(f"| Бюджет, п.п. | Выбор | Ускорение | ΔWER dev, п.п. | Модель, MB | {mem_name}, MB | Почти так же быстро |")
        print("|---|---|---|---|---|---|---|")
        winners = []
        for b in BUDGETS:
            best, ties = select(cands, b)
            if best is None:
                print(f"| {b:+g} | — | | | | | |")
                continue
            winners.append(best["model"])
            tie = ", ".join(f'{t["model"]} {t["speedup"]:.2f}×' for t in ties) or "—"
            print(f'| {b:+g} | **{best["model"]}** | {best["speedup"]:.2f}× | {fmt_dwer(best, subsets, b)} '
                  f'| {best["mb"]:.0f} | {best["mem"]:.0f} | {tie} |')
        files = " / ".join(test_wer.rows["fp16"][s]["files"] for s in test_wer.subsets)
        wsrc = f", WER — `{test_wer_dir}`" if test_wer_dir else ""
        print(f"\n**Проверка на test** (`{test_dir}`{wsrc}; записей для WER {files} "
              f"по {' / '.join(test_wer.subsets)}):\n")
        print("| Выбор | Ускорение test | ΔWER test, п.п. |")
        print("|---|---|---|")
        for m in dict.fromkeys(winners):
            if m in test.rows and m in test_wer.rows:
                t = test.metrics(m, mem_col, test_wer if test_wer_dir else None)
                print(f'| {m} | {t["speedup"]:.2f}× | {fmt_dwer(t, test_wer.subsets)} |')
            else:
                print(f"| {m} | не прогонялся на test | |")
        print()

    print("## GPTQ на фиксированной карте, полное окно (dev)\n")
    print("| Устройство | Пара RTN → GPTQ | Ускорение | ΔWER GPTQ − RTN, п.п. |")
    print("|---|---|---|---|")
    for dev, (d, a, b) in PAIRS.items():
        run = Run(d)
        sub = run.subsets
        cell = []
        for s in sub:
            ca, cb = run.counts(a, s), run.counts(b, s)
            lo, hi = ev.bootstrap_diff(ca, cb)
            cell.append(f"{ev.rate(cb) - ev.rate(ca):+.2f} [{lo:+.1f}; {hi:+.1f}]")
        print(f"| {dev} (`{d}`) | {a} → {b} | {run.time(a) / run.time(b):.2f}× | {' / '.join(cell)} |")
    print("\nНа Xeon dev нет `m3_enc1_g64`, поэтому пара взята на равномерной карте Q4; "
          "на карте `m3_enc1` она замеряется в этапе 1. Смена карты при фиксированном GPTQ — этап 2.")


if __name__ == "__main__":
    main()
