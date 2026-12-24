"""Peak RAM and speed of every omniASR GGUF variant in crispasr on CPU (no WER).

Goes one model variant at a time (CTC 300M -> 7B, then LLM 300M -> 7B). With --build, missing
GGUFs of a variant are made first (scripts/make_models.sh --delete-source); with --delete-after,
the variant's GGUFs are deleted once all its levels are measured, so only one variant's files are
ever on disk. Every model uses the same 5 FLEURS clips: the longest clip in the language's
clips.seed2027.n100.tsv plus the first 4 others in sample order.

Per model, one process at a time, each pinned to fixed cores (taskset; default: the first --threads
cores this process may use, e.g. 0-3, or the container's own cores if it is limited to others):
  peak RAM  crispasr CLI on the 5 clips under GNU time (/usr/bin/time -v); same flags as the CLI
            runner (src/edge_speech/runners.py): -ng, no language-ID model, no punctuation model.
  speed     crispasr Python bindings (as the session runner): load once, 1 untimed warm-up pass,
            then 3 timed passes with every clip timed on its own. RTFx = total audio / total
            wall-clock per pass, median of the passes; median per-clip RTF = median over clips of
            each clip's median RTF across the passes.
Before each model the pinned cores are checked for other load; busy cores are waited on (60 s),
then logged in the CSV (cores_busy_pct). The run stops at the first model that fails (error message
in the CSV's error column), keeping its files so a re-run retries it without rebuilding.

  uv run scripts/measure_peak_ram.py                               # models already in models/
  uv run scripts/measure_peak_ram.py --build --delete-after        # build, measure, delete, next
  uv run scripts/measure_peak_ram.py --language lg_ug
  uv run scripts/measure_peak_ram.py --kinds ctc --sizes 7B --levels f32 q8_0 q4_k --repeats 1

Linux only (taskset, GNU time, /proc/stat). Speed needs the crispasr bindings and CRISPASR_LIB_PATH
(README quickstart). Writes results/peak_ram/{language}.csv (MB = MiB) after every model, with CPU
model, threads, cores, crispasr version and commit, and this repo's commit. Re-running skips models
already measured ok.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from edge_speech.config import load_registry
from edge_speech.evaluate import host_info

KINDS = {"ctc": "omniasr", "llm": "omniasr-llm"}  # model kind -> crispasr backend
SIZES = ["300M", "1B", "3B", "7B"]
LEVELS = ["f32", "f16", "q8_0", "q5_k", "q4_k", "q3_k", "q2_k"]
TASKSET, GNU_TIME = "taskset", "/usr/bin/time"
# F32 GGUF size (GiB), measured in earlier runs; LLM 7B estimated (LLM = CTC + ~4.85 GiB decoder).
# A build holds the checkpoint (~F32 size), F32 and F16 at once: ~2.5x F32 of free disk.
F32_GIB = {("ctc", "300M"): 1.21, ("ctc", "1B"): 3.63, ("ctc", "3B"): 11.48, ("ctc", "7B"): 24.23,
           ("llm", "300M"): 6.06, ("llm", "1B"): 8.48, ("llm", "3B"): 16.30, ("llm", "7B"): 29.1}


def clean_variant(models_dir: Path, kind: str, size: str, keep_gguf: bool = False) -> None:
    """Delete a variant's checkpoint, unfinished .tmp files and, unless keep_gguf, its GGUFs."""
    paths = [*models_dir.glob(f"omniasr-{kind}-{size.lower()}-*.gguf{'.tmp' if keep_gguf else '*'}"),
             models_dir / "src" / f"omniASR-{kind.upper()}-{size}"]
    for path in paths:
        if path.is_dir():
            print(f"delete {path}/")
            shutil.rmtree(path)
        elif path.exists():
            print(f"delete {path}")
            path.unlink()
MAX_RSS = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
FIELDS = ["kind", "size", "level", "model", "model_size_mb", "peak_rss_mb", "rtfx", "median_clip_rtf",
          "rtfx_passes", "load_s", "status", "threads", "cores", "cores_busy_pct", "cpu_model",
          "cpu_physical_cores", "crispasr_version", "crispasr_commit", "repo_commit", "language", "clips",
          "audio_s", "longest_clip_s", "error"]


def pick_clips(tsv: Path, n: int) -> list[tuple[str, float]]:
    """The longest clip plus the first n-1 others, in sample order: (file name, seconds)."""
    with open(tsv, newline="") as f:
        rows = [(r["file_name"], float(r["duration_s"])) for r in csv.DictReader(f, delimiter="\t")]
    longest = max(rows, key=lambda r: r[1])
    return [longest] + [r for r in rows if r != longest][: n - 1]


def parse_cores(spec: str) -> list[int]:
    cores = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cores += range(int(lo), int(hi or lo) + 1)
    return cores


def busy_pct(cores: list[int], seconds: float = 1.0) -> float:
    """Highest utilisation (%) of any of the given cores over `seconds`, from /proc/stat."""
    def snapshot():
        stats = {}
        for line in open("/proc/stat"):
            name, *values = line.split()
            if name.startswith("cpu") and name[3:].isdigit() and int(name[3:]) in cores:
                values = [int(v) for v in values]
                stats[name] = (values[3] + values[4], sum(values))  # idle + iowait, total
        return stats
    before = snapshot()
    time.sleep(seconds)
    after = snapshot()
    return max(100 * (1 - (after[c][0] - before[c][0]) / max(after[c][1] - before[c][1], 1)) for c in after)


def wait_idle(cores: list[int], limit: float, timeout: float = 60) -> float:
    deadline = time.monotonic() + timeout
    while (busy := busy_pct(cores)) > limit and time.monotonic() < deadline:
        print(f"wait  cores {cores} {busy:.0f}% busy")
    if busy > limit:
        print(f"WARN  cores {cores} still {busy:.0f}% busy; timing may be off")
    return round(busy, 1)


def crispasr_version(crisp_bin: Path) -> tuple[str, str]:
    out = subprocess.run([str(crisp_bin), "--version"], capture_output=True, text=True)
    text = out.stdout + out.stderr
    version, sha = re.search(r"version\s*:\s*(\S+)", text), re.search(r"git sha\s*:\s*(\S+)", text)
    return (version.group(1) if version else ""), (sha.group(1) if sha else "")


def time_worker(job: dict) -> None:
    """Runs in its own pinned process: load once, warm up, time each clip; print JSON."""
    import crispasr  # type: ignore[import-not-found]
    from edge_speech.data import load_audio

    audio = [load_audio(Path(w)) for w in job["wavs"]]
    kwargs = {"backend": job["backend"], "use_gpu": False, "n_threads": job["threads"]}
    if os.getenv("CRISPASR_LIB_PATH"):
        kwargs["lib_path"] = os.environ["CRISPASR_LIB_PATH"]
    start = time.perf_counter()
    session = crispasr.Session(job["model"], **kwargs)
    load_s = time.perf_counter() - start
    latencies = []
    for _ in range(1 + job["repeats"]):  # the first pass is the warm-up
        times = []
        for a, sr in audio:
            start = time.perf_counter()
            list(session.transcribe(a, sr, language=job["lang"]))
            times.append(time.perf_counter() - start)
        latencies.append(times)
    print(json.dumps({"load_s": load_s, "latencies": latencies[1:], "durations": [len(a) / sr for a, sr in audio]}))


def one_line(text: str, limit: int = 400) -> str:
    return " | ".join(line.strip() for line in text.strip().splitlines() if line.strip())[-limit:]


def default_cores(threads: int) -> str:
    """The first `threads` CPUs this process may run on (a container may be limited to e.g. 32-63)."""
    return ",".join(str(c) for c in sorted(os.sched_getaffinity(0))[:threads])


def measure(model: Path, backend: str, args, lang_code: str, wavs: list[Path], tmp: str) -> dict:
    pin = [TASKSET, "-c", args.cores]
    cmd = [*pin, GNU_TIME, "-v", str(args.crisp_bin), "--backend", backend, "-m", str(model), "-l", lang_code,
           "-oj", "-np", "--lid-backend", "off", "--punc-model", "none", "-ng", "-t", str(args.threads)]
    for i, wav in enumerate(wavs):
        cmd += ["-f", str(wav), "-of", f"{tmp}/{i}"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    rss = MAX_RSS.search(proc.stderr)
    result = {"peak_rss_mb": round(int(rss.group(1)) / 1024, 1) if rss else "",
              "status": "ok" if proc.returncode == 0 else f"rss run exit {proc.returncode}"}
    if proc.returncode != 0:  # crispasr's own message is what comes before GNU time's report
        return result | {"peak_rss_mb": "", "error": one_line(proc.stderr.split("Command being timed:")[0])}

    job = {"model": str(model), "backend": backend, "lang": lang_code, "threads": args.threads,
           "repeats": args.repeats, "wavs": [str(w) for w in wavs]}
    proc = subprocess.run([*pin, sys.executable, __file__, "_time", json.dumps(job)], capture_output=True, text=True)
    if proc.returncode != 0:
        return result | {"status": f"speed run exit {proc.returncode}", "error": one_line(proc.stderr)}
    t = json.loads(proc.stdout.strip().splitlines()[-1])
    passes = [sum(t["durations"]) / sum(lat) for lat in t["latencies"]]
    clip_rtf = [statistics.median(lat[i] for lat in t["latencies"]) / d for i, d in enumerate(t["durations"])]
    return result | {"rtfx": round(statistics.median(passes), 2), "median_clip_rtf": round(statistics.median(clip_rtf), 4),
                     "rtfx_passes": ";".join(f"{x:.2f}" for x in passes), "load_s": round(t["load_s"], 2)}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--language", default="luo_ke", help="FLEURS config whose clips to use")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cores", help="taskset core list to pin to (default: first --threads allowed cores)")
    p.add_argument("--repeats", type=int, default=3, help="timed passes after the warm-up")
    p.add_argument("--max-busy", type=float, default=10, help="%% load on the pinned cores that counts as busy")
    p.add_argument("--clips", type=int, default=5)
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS))
    p.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    p.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS,
                   help="levels to measure (default: all); --build still makes every level")
    p.add_argument("--build", action="store_true", help="make a variant's missing GGUFs with make_models.sh")
    p.add_argument("--delete-after", action="store_true", help="delete a variant's GGUFs once measured")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--crisp-bin", type=Path, default=Path("bin/crispasr"))
    p.add_argument("--out", type=Path, default=Path("results/peak_ram"))
    args = p.parse_args()

    args.cores = args.cores or default_cores(args.threads)
    cores = parse_cores(args.cores)
    allowed = os.sched_getaffinity(0)
    if not set(cores) <= allowed:
        raise SystemExit(f"--cores {args.cores} not all available to this process; allowed: {sorted(allowed)}")
    if len(cores) != args.threads:
        print(f"WARN  {args.threads} threads on {len(cores)} pinned cores ({args.cores})")
    if args.build and args.models_dir.resolve() != Path("models").resolve():
        raise SystemExit("--build writes to models/ (make_models.sh); don't combine it with --models-dir")
    if not Path(GNU_TIME).is_file():
        raise SystemExit(f"{GNU_TIME} not found (apt-get install -y time)")
    check = subprocess.run([TASKSET, "-c", args.cores, GNU_TIME, "-v", "true"], capture_output=True, text=True)
    if check.returncode != 0:
        raise SystemExit(f"pinning/timing check failed ({TASKSET} -c {args.cores} {GNU_TIME} -v true): "
                         f"{one_line(check.stderr)}")
    registry = load_registry()
    lang_code = registry.languages[args.language].omni_code
    lang_dir = registry.dataset("fleurs").lang_dir(args.language)
    clips = pick_clips(Path("results/fleurs") / args.language / "clips.seed2027.n100.tsv", args.clips)
    wavs = [lang_dir / name for name, _ in clips]
    missing_wavs = [w for w in wavs if not w.is_file()]
    if missing_wavs:
        raise SystemExit(f"missing audio {missing_wavs[0]}: run scripts/download_fleurs.py --languages {args.language}")

    host = host_info()
    version, commit = crispasr_version(args.crisp_bin)
    context = {"threads": args.threads, "cores": args.cores, "cpu_model": host["cpu_model"],
               "cpu_physical_cores": host["cpu_physical_cores"], "crispasr_version": version,
               "crispasr_commit": commit, "repo_commit": host["git_commit"], "language": args.language,
               "clips": len(wavs), "audio_s": round(sum(s for _, s in clips), 2), "longest_clip_s": clips[0][1]}
    print(f"{host['cpu_model']} | crispasr {version} ({commit}) | {args.threads} threads on cores {args.cores}")
    print(f"{args.language} clips ({', '.join(f'{s:.1f}s' for _, s in clips)}), 1 warm-up + {args.repeats} timed passes")

    out_csv = args.out / f"{args.language}.csv"
    rows = list(csv.DictReader(open(out_csv))) if out_csv.is_file() else []
    done = {r["model"] for r in rows if r.get("status") == "ok" and r.get("rtfx")}

    with tempfile.TemporaryDirectory(prefix="peak-ram-") as tmp:
        for kind in args.kinds:
            for size in args.sizes:
                models = [args.models_dir / f"omniasr-{kind}-{size.lower()}-{level}.gguf" for level in args.levels]
                todo = [m for m in models if m.name not in done]
                if not todo:
                    print(f"skip  {kind} {size}: already measured")
                    if args.delete_after:  # files left by a run interrupted before its cleanup
                        clean_variant(args.models_dir, kind, size)
                    continue
                if args.build and not all(m.is_file() for m in todo):
                    clean_variant(args.models_dir, kind, size, keep_gguf=True)  # leftovers of a failed build
                    need = 2.5 * F32_GIB[(kind, size)] + 1
                    free = shutil.disk_usage(args.models_dir.resolve()).free / 2**30
                    if free < need:
                        raise SystemExit(f"{kind} {size} needs ~{need:.0f} GiB free to build, "
                                         f"{free:.0f} GiB free in {args.models_dir}: free space or skip this size")
                    print(f"build {kind} {size} (~{need:.0f} GiB needed, {free:.0f} GiB free)")
                    build = subprocess.run(["scripts/make_models.sh", "--size", size, kind, "--delete-source"])
                    if build.returncode != 0 and all(m.is_file() for m in models):
                        print(f"WARN  make_models.sh exited {build.returncode} but every {kind} {size} GGUF "
                              "was made; measuring them")
                    elif build.returncode != 0:
                        clean_variant(args.models_dir, kind, size)
                        raise SystemExit(f"building {kind} {size} failed (exit {build.returncode}); "
                                         "its files were deleted. Fix the error above and re-run.")

                for model in todo:
                    if not model.is_file():
                        print(f"skip  {model.name}: missing")
                        continue
                    row = {"kind": kind, "size": size, "level": model.stem.rsplit("-", 1)[1], "model": model.name,
                           "model_size_mb": round(model.stat().st_size / 2**20, 1),
                           "cores_busy_pct": wait_idle(cores, args.max_busy), **context}
                    row |= measure(model, KINDS[kind], args, lang_code, wavs, tmp)
                    print(f"done  {model.name}: {row['peak_rss_mb']} MB peak RSS, RTFx {row.get('rtfx', '')}")
                    rows = [r for r in rows if r["model"] != model.name] + [row]
                    write_csv(out_csv, rows)
                    if row["status"] != "ok":
                        raise SystemExit(f"{model.name} failed ({row['status']}): {row.get('error', '')}\n"
                                         f"Stopped; {kind} {size} files kept so a re-run retries without rebuilding.")

                if args.delete_after:
                    clean_variant(args.models_dir, kind, size)

    if not rows:
        raise SystemExit(f"no models measured (none found in {args.models_dir}; try --build)")
    print(f"\n{'model':<30} {'file MB':>8} {'peak RSS MB':>11} {'RTFx':>7} {'clip RTF':>9}  status")
    for r in rows:
        num = lambda key, nd: f"{float(r[key]):.{nd}f}" if r.get(key) not in ("", None) else "-"
        print(f"{r['model']:<30} {num('model_size_mb', 1):>8} {num('peak_rss_mb', 1):>11} "
              f"{num('rtfx', 2):>7} {num('median_clip_rtf', 4):>9}  {r['status']}")
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "_time":
        time_worker(json.loads(sys.argv[2]))
    else:
        main()
