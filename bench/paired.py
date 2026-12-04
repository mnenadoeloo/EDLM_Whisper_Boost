"""Paired timing runs for team-benchmark-plan.md, step 2.

All models are loaded once per audio context they use and stay in memory. Each call decodes one record. Each variant (model@window)
first warms up on one record per audio context it will use, then runs N rounds. Within a round every record
is decoded by every variant back to back; the variant order shifts cyclically each round.
Run from the repo root after bench/run.sh. For its default run directory, an A100 example is:

  uv run --no-project python bench/paired.py --models .work/team-bench/models/fp16.bin .work/team-bench/models/fp16.bin@gptq \
      --manifests ../asr_data/dev_en.tsv ../asr_data/dev_ru.tsv --hf ../whisper-small \
      --panel bench/panel_dev.tsv --out .work/team-bench/results/paired/gpu_fp16_windows \
      --compare fp16:fp16+gptq --fallback

Outputs: runs.tsv (one row per decode: wall, mel/encode/decode/batchd/prompt/sample ms, tokens, fallbacks, text),
results.csv (per variant and subset, plus "all"), compare.txt, meta.json.
"""
import argparse, csv, ctypes as ct, hashlib, json, os, platform, re, statistics, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "calib"))
import evaluate as ev  # noqa: E402  audio_ctx, normalize_ru, counts, rate, bootstrap_diff

STAGES = ("mel", "sample", "encode", "decode", "batchd", "prompt")


def parse_timings(log):
    """whisper_print_timings output -> ({stage: ms}, cumulative fail_p, cumulative fail_h)."""
    ms = {k: float(re.search(rf"{k} time =\s*([\d.]+) ms", log)[1]) for k in STAGES}
    f = re.search(r"fallbacks =\s*(\d+) p /\s*(\d+) h", log)
    return ms, int(f[1]), int(f[2])


def pick_panel(rows, k):
    """k records spread evenly over the duration range (shortest and longest included)."""
    rows = sorted(rows, key=lambda r: (r["duration"], r["id"]))
    assert len(rows) >= k, f"only {len(rows)} records, panel needs {k}"
    return [rows[round(i * (len(rows) - 1) / (k - 1))] for i in range(k)]


def round_order(variants, r):
    """Cyclic shift: over len(variants) rounds every variant takes every position once."""
    return variants[r % len(variants):] + variants[:r % len(variants)]


def ratio_ci(tx, ty, n=10000):
    """95% CI of sum(tx)/sum(ty), paired over records."""
    idx = np.random.default_rng(42).integers(0, len(tx), (n, len(tx)))
    return np.percentile(tx[idx].sum(1) / ty[idx].sum(1), [2.5, 97.5])


def self_check():
    log = ("whisper_print_timings:     fallbacks =   2 p /   1 h\nwhisper_print_timings:      mel time =     3.10 ms\n"
           + "".join(f"whisper_print_timings:   {k} time =    12.50 ms /     4 runs (     3.12 ms per run)\n"
                     for k in STAGES[1:]))
    assert parse_timings(log) == ({"mel": 3.1, **{k: 12.5 for k in STAGES[1:]}}, 2, 1)
    rows = [{"duration": d, "id": str(d)} for d in range(10)]
    assert [r["duration"] for r in pick_panel(rows, 4)] == [0, 3, 6, 9]
    assert [round_order(list("abc"), r) for r in range(3)] == [list("abc"), list("bca"), list("cab")]
    assert [round_order([0, 1], r) for r in range(3)] == [[0, 1], [1, 0], [0, 1]]
    lo, hi = ratio_ci(np.array([2.0, 4.0, 6.0]), np.array([1.0, 2.0, 3.0]))
    assert lo == hi == 2.0


def load_lib(runtime, build):
    lib_dir = runtime / build / "src"
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "resident.so"
        subprocess.run(["c++", "-std=c++17", "-O2", "-fPIC", "-shared", ROOT / "bench/resident.cpp",
                        "-I", runtime / "include", "-I", runtime / "ggml/include", "-L", lib_dir,
                        "-lwhisper", f"-Wl,-rpath,{lib_dir}", "-o", so], check=True)
        lib = ct.CDLL(str(so))
    lib.rb_open.argtypes, lib.rb_open.restype = [ct.c_char_p, ct.c_bool], ct.c_void_p
    lib.rb_decode.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_char_p, ct.c_int, ct.c_int, ct.c_bool]
    lib.rb_decode.restype = ct.c_int
    for f in ("rb_text", "rb_timings"):
        getattr(lib, f).argtypes, getattr(lib, f).restype = [ct.c_void_p], ct.c_char_p
    lib.rb_wall_ms.argtypes, lib.rb_wall_ms.restype = [ct.c_void_p], ct.c_double
    lib.rb_tokens.argtypes, lib.rb_tokens.restype = [ct.c_void_p], ct.c_int
    return lib


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    self_check()
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="path[@full|mp768|gptq]; the first is the reference")
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--panel", required=True, help="subset<TAB>id list; created from the manifests if missing")
    ap.add_argument("--per-subset", type=int, default=50, help="panel size per subset when creating it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf", help="HF whisper-small dir (normalizer.json), needed for English subsets")
    ap.add_argument("--compare", nargs="*", default=[], help="pairs like fp16:fp16+mp768")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cpus", help="core list, e.g. 8,9,10,11")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fallback", action="store_true", help="temperature fallback (whisper-cli without -nf)")
    ap.add_argument("--runtime", default=str(ROOT / "mixed-precision/.work/whisper.cpp"))
    ap.add_argument("--build", default="build-cuda", help="build dir inside --runtime (CPU-only build: build)")
    a = ap.parse_args()
    if Path(a.out).is_dir() and any(Path(a.out).iterdir()):
        raise SystemExit(f"{a.out} is not empty: pick another --out or remove it first")

    if a.cpus:  # ggml worker threads inherit the affinity
        os.sched_setaffinity(0, {int(c) for c in a.cpus.split(",")})

    specs = [(m.partition("@")[0], m.partition("@")[2] or "full") for m in a.models]
    names = [Path(p).stem + ("" if w == "full" else "+" + w) for p, w in specs]
    assert len(set(names)) == len(names), f"variant names must differ: {names}"
    pairs = [p.split(":") for p in a.compare]
    assert all(len(p) == 2 and set(p) <= set(names) for p in pairs), f"--compare must use {names}"

    rows = {}
    for manifest in a.manifests:
        for line in open(manifest, encoding="utf-8"):
            r = dict(zip(["path", "text", "id", "subset", "lang"], line.rstrip("\n").split("\t")))
            rows[r["subset"], r["id"]] = r
    norms = {"ru": ev.normalize_ru}
    if any(r["lang"] == "en" for r in rows.values()):
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
        assert a.hf, "--hf is needed for English subsets"
        norms["en"] = EnglishTextNormalizer(json.loads((Path(a.hf) / "normalizer.json").read_text()))

    panel_path = Path(a.panel)
    if not panel_path.exists():
        by_subset = {}
        for r in rows.values():
            if norms[r["lang"]](r["text"]):
                r["duration"] = sf.info(r["path"]).duration
                by_subset.setdefault(r["subset"], []).append(r)
        panel_path.write_text("".join(f"{s}\t{r['id']}\n" for s, rs in sorted(by_subset.items())
                                      for r in pick_panel(rs, a.per_subset)))
        print(f"panel written to {panel_path}", flush=True)
    panel = [rows[tuple(line.split("\t"))] for line in panel_path.read_text().splitlines()]
    subsets = list(dict.fromkeys(r["subset"] for r in panel))
    for r in panel:
        pcm, sr = sf.read(r["path"], dtype="float32")
        assert sr == 16000 and pcm.ndim == 1, f"{r['path']}: need 16 kHz mono"
        r["pcm"], r["duration"] = np.ascontiguousarray(pcm), len(pcm) / sr

    lib = load_lib(Path(a.runtime), a.build)
    # One whisper context per (model, audio_ctx), like whisper-cli with one -ac per process. With flash attention
    # the decoder reads kv_cross up to GGML_PAD(audio_ctx, 256) positions without a mask, and the encoder writes only
    # audio_ctx of them, so a context shared across window sizes leaks the previous record's tail into the result.
    handles = {}
    for path, window in specs:
        for ctx in sorted({ev.audio_ctx(window, r["duration"]) for r in panel}):
            if (path, ctx) not in handles:
                handles[path, ctx] = lib.rb_open(os.fsencode(path), not a.cpu)
                assert handles[path, ctx], f"could not load {path}"
    print(f"{len(handles)} contexts for {len({p for p, _ in specs})} model files", flush=True)
    fails = {k: (0, 0) for k in handles}

    def decode(v, r):
        path, window = specs[v]
        ctx = ev.audio_ctx(window, r["duration"])
        h = handles[path, ctx]
        rc = lib.rb_decode(h, r["pcm"].ctypes.data, len(r["pcm"]), r["lang"].encode(), a.threads, ctx, a.fallback)
        assert rc == 0, f"whisper_full failed ({rc}) on {r['id']} with {names[v]}"
        ms, fp, fh = parse_timings(lib.rb_timings(h).decode())
        fp0, fh0 = fails[path, ctx]
        fails[path, ctx] = fp, fh
        return {"audio_ctx": ctx, "wall_ms": round(lib.rb_wall_ms(h), 3), **{f"{k}_ms": ms[k] for k in STAGES},
                "tokens": lib.rb_tokens(h), "fail_p": fp - fp0, "fail_h": fh - fh0,
                "text": " ".join(lib.rb_text(h).decode(errors="replace").split())}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runtime_commit = subprocess.run(["git", "-C", a.runtime, "rev-parse", "HEAD"], capture_output=True, text=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True) if not a.cpu else None
    (out / "meta.json").write_text(json.dumps({
        "args": vars(a), "host": platform.node(), "cpu": platform.processor() or platform.machine(),
        "gpu": gpu.stdout.strip() if gpu else None, "runtime_commit": runtime_commit.stdout.strip(),
        "models": {p: {"sha256": sha256(p), "mb": round(os.path.getsize(p) / 2**20, 1)} for p in dict.fromkeys(p for p, _ in handles)},
        "contexts": [f"{Path(p).name}@{c}" for p, c in handles],
        "numa": {"cpu_nodes": sorted({n.name for c in os.sched_getaffinity(0)
                                      for n in Path(f"/sys/devices/system/cpu/cpu{c}").glob("node*")}),
                 "mems_allowed": re.search(r"Mems_allowed_list:\s*(\S+)", Path("/proc/self/status").read_text())[1]},
        "panel": str(panel_path), "files": {s: sum(r["subset"] == s for r in panel) for s in subsets},
    }, indent=1, ensure_ascii=False))

    variants = list(range(len(specs)))
    for v in variants:  # warm-up: one record per audio context this variant will use
        firsts = {}
        for r in panel:
            firsts.setdefault(ev.audio_ctx(specs[v][1], r["duration"]), r)
        for r in firsts.values():
            decode(v, r)
        print(f"warm-up {names[v]}: audio_ctx {sorted(firsts)}", flush=True)

    res = {}  # (variant, subset, id) -> [per-round dict]
    fields = ["round", "pos", "variant", "subset", "id", "duration", "audio_ctx", "wall_ms",
              *(f"{k}_ms" for k in STAGES), "tokens", "fail_p", "fail_h", "text"]
    with open(out / "runs.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for rnd in range(a.runs):
            order = round_order(variants, rnd)
            print(f"round {rnd + 1}/{a.runs}: {[names[v] for v in order]}", flush=True)
            for r in panel:
                for pos, v in enumerate(order):
                    d = decode(v, r)
                    res.setdefault((v, r["subset"], r["id"]), []).append(d)
                    w.writerow({"round": rnd, "pos": pos, "variant": names[v], "subset": r["subset"], "id": r["id"],
                                "duration": round(r["duration"], 3), **d})
                f.flush()  # progress: wc -l runs.tsv

    # per-record time = median over rounds; RTF of a round = sum(wall) / sum(audio)
    def recs(v, s):
        return [r for r in panel if s == "all" or r["subset"] == s]

    def times(v, s):
        return np.array([statistics.median(d["wall_ms"] for d in res[v, r["subset"], r["id"]]) for r in recs(v, s)])

    word = {}
    results = []
    for s in subsets + ["all"]:
        audio = sum(r["duration"] for r in recs(0, s))
        ref_rtf = None
        for v in variants:
            rr = recs(v, s)
            per_round = [sum(res[v, r["subset"], r["id"]][k]["wall_ms"] for r in rr) / 1000 / audio
                         for k in range(a.runs)]
            rtf = statistics.median(per_round)
            ref_rtf = ref_rtf or rtf
            first = [res[v, r["subset"], r["id"]][0] for r in rr]
            row = {"variant": names[v], "window": specs[v][1], "subset": s, "device": "cpu" if a.cpu else "gpu",
                   "files": len(rr), "audio_s": round(audio, 1), "wer": "", "dwer_pp": "", "rtf": round(rtf, 5),
                   "rtf_min": round(min(per_round), 5), "rtf_max": round(max(per_round), 5),
                   "speedup": round(ref_rtf / rtf, 3), "runs": a.runs,
                   **{f"{k}_s": round(sum(statistics.median(d[f"{k}_ms"] for d in res[v, r["subset"], r["id"]])
                                          for r in rr) / 1000, 3) for k in ("encode", "decode")},
                   "tokens": sum(d["tokens"] for d in first),
                   "fallbacks": sum(d["fail_p"] + d["fail_h"] for d in first),
                   "text_changed": sum(len({d["text"] for d in res[v, r["subset"], r["id"]]}) > 1 for r in rr),
                   "model_mb": round(os.path.getsize(specs[v][0]) / 2**20, 1)}
            if s != "all":
                norm = norms[rr[0]["lang"]]
                word[v, s] = ev.counts([norm(r["text"]) for r in rr], [norm(d["text"]) for d in first],
                                       ev.jiwer.process_words)
                row["wer"] = round(float(ev.rate(word[v, s])), 3)
                row["dwer_pp"] = round(float(ev.rate(word[v, s]) - ev.rate(word[0, s])), 3)
            results.append(row)
            print(row, flush=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)

    lines = []
    for x, y in pairs:
        vx, vy = names.index(x), names.index(y)
        for s in subsets + ["all"]:
            lo, hi = ratio_ci(times(vx, s), times(vy, s))
            line = f"{s}: time({x}) / time({y}) = {times(vx, s).sum() / times(vy, s).sum():.3f}x, 95% CI [{lo:.3f}, {hi:.3f}]"
            if s != "all":
                wlo, whi = ev.bootstrap_diff(word[vx, s], word[vy, s])
                d = ev.rate(word[vy, s]) - ev.rate(word[vx, s])
                line += f"; WER({y}) - WER({x}) = {d:+.3f} pp, 95% CI [{wlo:+.3f}, {whi:+.3f}]"
            lines.append(line)
            print(line)
    (out / "compare.txt").write_text("".join(l + "\n" for l in lines))
    for h in handles.values():
        lib.rb_close(h)


if __name__ == "__main__":
    main()
