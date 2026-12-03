"""Step 1 of team-benchmark-plan.md: per-device tables from bench/results/test/*/results.csv.

Run from bench/: python tables.py > results/test/tables.md
"""
import csv

DEVICES = [("Xeon Gold 6338 (CPU, 4 ядра)", "results/test/cpu/results.csv"),
           ("NVIDIA A100 (GPU, fallback)", "results/test/gpu_fallback/results.csv")]
SUBSETS = [("test_ru", "Golos RU"), ("test_en_clean", "EN clean"), ("test_en_other", "EN other")]


def table(path):
    rows = {}
    for r in csv.DictReader(open(path)):
        rows.setdefault(r["model"], {})[r["subset"]] = r
    ref = rows["fp16"]
    out = []
    head = ["Модель"]
    for s, name in SUBSETS:
        head += [f"{name} n", "WER", "ΔWER п.п.", "RTF", "×"]
    out.append("| " + " | ".join(head + ["RTF общий", "× общий"]) + " |")
    out.append("|" + "---|" * (len(head) + 2))
    ref_t = sum(float(ref[s]["rtf"]) * float(ref[s]["audio_s"]) for s, _ in SUBSETS)
    audio = sum(float(ref[s]["audio_s"]) for s, _ in SUBSETS)
    for model, sub in rows.items():
        cells, t = [model], 0.0
        for s, _ in SUBSETS:
            r, b = sub[s], ref[s]
            # speedup only makes sense on the same files as the reference
            assert (r["files"], r["audio_s"]) == (b["files"], b["audio_s"]), (model, s)
            t += float(r["rtf"]) * float(r["audio_s"])
            cells += [r["files"], f'{float(r["wer"]):.2f}', f'{float(r["wer"]) - float(b["wer"]):+.2f}',
                      f'{float(r["rtf"]):.4f}', f'{float(b["rtf"]) / float(r["rtf"]):.2f}']
        cells += [f"{t / audio:.4f}", f"{ref_t / t:.2f}"]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


print("Эталон — `fp16` с полным окном на том же устройстве. Общий RTF = суммарное время / суммарная длительность аудио; "
      "× = RTF эталона / RTF кандидата на тех же файлах. Суффикс `+mp768` — адаптивное окно от 768, "
      "`+gptq` — ступенчатое окно 512/1024/полное (не GPTQ-веса). Один прогон.\n")
for name, path in DEVICES:
    print(f"## {name}\n\n{table(path)}\n")
