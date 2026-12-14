"""Aggregate result JSONL files into summary tables and per-language plots.

    edge-speech-analyze                     # reads results/<dataset>/, writes into it
    edge-speech-analyze --results-dir path --no-plots

<dataset> is --dataset, by default the only entry in configs/datasets.yaml. Each dataset gets its
own tables, so other datasets' results under results/ are neither read nor overwritten.

Writes, into results/<dataset>/:
    summary.csv                      one row per dataset × language × backend × model, with bootstrap
                                     95% CIs and the paired difference from the same model's baseline
                                     (F32 when present, else F16)
    table_model_level_language.csv   primary metric (WER) as model × level rows, language columns
    table_model_level_language.md    the same, with 95% CIs, for the paper
    plots/                           per-language accuracy and speed bar charts

Metrics are recomputed from the raw reference/prediction stored in each record, so changing
the normalizer re-scores old runs too.

Bootstrap: utterances are resampled with replacement (1,000 resamples, fixed seed) and the
corpus-level rate (total errors / total reference words) is recomputed for each resample;
the CI is the 2.5th-97.5th percentile. The paired bootstrap resamples the clips both
configurations transcribed, the same indices for both, and reports the CI of
(config − baseline) and a two-sided p-value. Models are matched to their baseline by name: the
model label with its quant tag (q4_k, q8_0, ...) removed, at level f32 if that model has an f32
run in the same dataset × language × backend, otherwise f16 (the column baseline_level says
which). A label without a quant tag counts as f16.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import jiwer
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from .config import DEFAULT_OUTPUT_DIR, DEFAULT_REGISTRY_DIR, QUANT_PATTERN, ConfigError, LanguageSpec, load_registry
from .evaluate import read_records
from .metrics import corpus_scores
from .normalize import normalize_text

matplotlib.use("Agg")

BASELINE_LEVEL = "f16"  # level assumed for a label without a quant tag
BASELINE_PREFERENCE = ("f32", "f16")  # reference level for the paired deltas, first one present
QUANT_ORDER = ["f32", "bf16", "f16", "q8_0", "q6_k", "q5_k", "q5_1", "q5_0", "q4_k", "q4_1", "q4_0", "q3_k", "q2_k", "tq2_0"]
GROUP_KEYS = ("dataset", "dataset_lang", "backend", "model")
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 2027


@dataclass
class SummaryRow:
    dataset: str
    dataset_lang: str
    backend: str
    model: str
    model_family: str
    level: str
    language: str | None
    language_name: str
    script_group: str | None
    runner: str | None
    samples: int
    wer: float
    wer_ci_low: float
    wer_ci_high: float
    cer: float
    cer_ci_low: float
    cer_ci_high: float
    primary_metric: str
    delta_wer: float = math.nan
    delta_wer_ci_low: float = math.nan
    delta_wer_ci_high: float = math.nan
    delta_wer_p: float = math.nan
    delta_cer: float = math.nan
    delta_cer_ci_low: float = math.nan
    delta_cer_ci_high: float = math.nan
    delta_cer_p: float = math.nan
    paired_samples: int = 0
    baseline_level: str = ""
    rtf: float = math.nan
    rtfx: float = math.nan
    latency_p50_s: float | None = None
    latency_p90_s: float | None = None
    model_load_s: float | None = None
    peak_rss_mb: float | None = None
    model_file_mb: float | None = None
    model_bpw: float | None = None
    total_audio_s: float = 0.0
    latency_methods: str = ""
    threads: str = ""
    cpu_model: str = ""
    crispasr_version: str = ""
    git_commit: str = ""
    sample_seed: str = ""
    source: str = ""


CSV_FIELDS = list(SummaryRow.__dataclass_fields__)


@dataclass
class Counts:
    """Per-utterance error and reference counts, keyed by clip id, for the bootstrap."""

    ids: list[str]
    word_errors: np.ndarray
    words: np.ndarray
    char_errors: np.ndarray
    chars: np.ndarray


@dataclass
class RecordGroup:
    records: list[dict[str, Any]] = field(default_factory=list)
    sources: set[str] = field(default_factory=set)


def result_files(results_dir: Path) -> list[Path]:
    files = []
    for path in Path(results_dir).rglob("*.jsonl"):
        if not path.name.endswith(".errors.jsonl"):
            files.append(path)
    return sorted(files)


def split_model_label(label: str) -> tuple[str, str]:
    """'omniasr-ctc-7b-q4_k' -> ('omniasr-ctc-7b', 'q4_k'); no quant tag -> (label, 'f16')."""
    match = QUANT_PATTERN.search(label)
    if match is None:
        return label, BASELINE_LEVEL
    start, end = match.span(1)
    family = (label[:start] + label[end:]).strip("-_.")
    family = family.replace("--", "-").replace("__", "_")
    return family or label, match.group(1).lower()


def _level_rank(level: str) -> int:
    base = level.split("+")[0]
    rank = QUANT_ORDER.index(base) if base in QUANT_ORDER else len(QUANT_ORDER)
    return rank * 2 + ("+" in level)


def sort_key(row: SummaryRow) -> tuple[Any, ...]:
    return (row.dataset, row.backend, row.model_family, _level_rank(row.level), row.dataset_lang)


def _has_group_keys(record: dict[str, Any]) -> bool:
    return all(record.get(key) is not None for key in GROUP_KEYS)


def _group_records(results_dir: Path) -> tuple[dict[tuple[str, ...], RecordGroup], list[str]]:
    groups: dict[tuple[str, ...], RecordGroup] = defaultdict(RecordGroup)
    warnings: list[str] = []
    for path in result_files(results_dir):
        records = read_records(path)
        usable = [record for record in records if _has_group_keys(record)]
        ignored = len(records) - len(usable)
        if ignored:
            warnings.append(f"{path}: {ignored} record(s) without metadata ignored")
        for record in usable:
            key = tuple(str(record[name]) for name in GROUP_KEYS)
            groups[key].records.append(record)
            groups[key].sources.add(str(path))
    return groups, warnings


def utterance_counts(records: Sequence[dict[str, Any]]) -> Counts:
    ids, word_errors, words, char_errors, chars = [], [], [], [], []
    for record in records:
        reference = normalize_text(str(record["reference"]))
        if not reference:
            continue
        prediction = normalize_text(str(record.get("prediction") or ""))
        w = jiwer.process_words(reference, prediction)
        c = jiwer.process_characters(reference, prediction)
        ids.append(str(record.get("id", record.get("idx"))))
        word_errors.append(w.substitutions + w.deletions + w.insertions)
        words.append(w.hits + w.substitutions + w.deletions)
        char_errors.append(c.substitutions + c.deletions + c.insertions)
        chars.append(c.hits + c.substitutions + c.deletions)
    return Counts(ids, *(np.asarray(values, dtype=float) for values in (word_errors, words, char_errors, chars)))


def _resample_indices(n: int, seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(N_BOOTSTRAP, n))


def _rates(errors: np.ndarray, totals: np.ndarray, idx: np.ndarray) -> np.ndarray:
    denominators = totals[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominators > 0, errors[idx].sum(axis=1) / denominators, np.nan)


def bootstrap_ci(errors: np.ndarray, totals: np.ndarray) -> tuple[float, float]:
    if len(errors) == 0:
        return math.nan, math.nan
    rates = _rates(errors, totals, _resample_indices(len(errors)))
    low, high = np.nanpercentile(rates, [2.5, 97.5])
    return float(low), float(high)


def paired_bootstrap(
    errors_a: np.ndarray, totals_a: np.ndarray, errors_b: np.ndarray, totals_b: np.ndarray
) -> tuple[float, float, float, float]:
    """Difference a − b of corpus rates on paired utterances: (delta, ci_low, ci_high, p)."""
    if len(errors_a) == 0:
        return math.nan, math.nan, math.nan, math.nan
    delta = errors_a.sum() / totals_a.sum() - errors_b.sum() / totals_b.sum()
    idx = _resample_indices(len(errors_a))
    deltas = _rates(errors_a, totals_a, idx) - _rates(errors_b, totals_b, idx)
    low, high = np.nanpercentile(deltas, [2.5, 97.5])
    # Two-sided p: how often the resampled difference lands on the other side of zero.
    p = 2 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))
    return float(delta), float(low), float(high), float(min(1.0, p))


def _join_unique(records: list[dict[str, Any]], key: str) -> str:
    values = {str(record.get(key)) for record in records if record.get(key) is not None}
    return ";".join(sorted(values))


def _read_summary(sources: set[str]) -> dict[str, Any]:
    for source in sorted(sources):
        summary_path = Path(source).with_suffix(".summary.json")
        if summary_path.is_file():
            with open(summary_path, "r", encoding="utf-8") as f:
                return json.load(f)
    return {}


def _mb(value: Any) -> float | None:
    return None if value is None else round(float(value) / 1e6, 1)


def _summary_row(
    key: tuple[str, ...], group: RecordGroup, counts: Counts, languages: dict[str, LanguageSpec]
) -> SummaryRow:
    dataset, dataset_lang, backend, model = key
    first = group.records[0]
    try:
        scores = corpus_scores(group.records)
    except ValueError as exc:
        raise ValueError(f"{';'.join(sorted(group.sources))}: {exc}") from exc
    language_code = first.get("language")
    if language_code not in languages:
        raise ConfigError(f"{sorted(group.sources)[0]}: language {language_code!r} is not in languages.yaml")
    language = languages[language_code]
    wer_low, wer_high = bootstrap_ci(counts.word_errors, counts.words)
    cer_low, cer_high = bootstrap_ci(counts.char_errors, counts.chars)
    summary = _read_summary(group.sources)
    family, level = split_model_label(model)
    return SummaryRow(
        dataset=dataset,
        dataset_lang=dataset_lang,
        backend=backend,
        model=model,
        model_family=family,
        level=level,
        language=language_code,
        language_name=language.name,
        script_group=language.script_group,
        runner=first.get("runner"),
        samples=scores.samples,
        wer=scores.wer,
        wer_ci_low=wer_low,
        wer_ci_high=wer_high,
        cer=scores.cer,
        cer_ci_low=cer_low,
        cer_ci_high=cer_high,
        primary_metric="wer" if language.space_delimited else "cer",
        rtf=scores.rtf,
        rtfx=scores.rtfx,
        latency_p50_s=summary.get("latency_p50_s"),
        latency_p90_s=summary.get("latency_p90_s"),
        model_load_s=summary.get("model_load_s"),
        peak_rss_mb=_mb(summary.get("peak_rss_bytes")),
        model_file_mb=_mb(first.get("model_file_bytes")),
        model_bpw=first.get("model_bpw"),
        total_audio_s=scores.total_audio_s,
        latency_methods=_join_unique(group.records, "latency_method"),
        threads=_join_unique(group.records, "threads"),
        cpu_model=_join_unique(group.records, "cpu_model"),
        crispasr_version=_join_unique(group.records, "crispasr_version"),
        git_commit=_join_unique(group.records, "git_commit"),
        sample_seed=_join_unique(group.records, "sample_seed"),
        source=";".join(sorted(group.sources)),
    )


def _add_baseline_deltas(rows: list[SummaryRow], counts: dict[int, Counts]) -> None:
    candidates: dict[tuple[str, ...], dict[str, int]] = defaultdict(dict)
    for i, row in enumerate(rows):
        if row.level in BASELINE_PREFERENCE:
            candidates[(row.dataset, row.dataset_lang, row.backend, row.model_family)][row.level] = i
    baselines = {
        key: next(levels[level] for level in BASELINE_PREFERENCE if level in levels)
        for key, levels in candidates.items()
    }
    for i, row in enumerate(rows):
        base_i = baselines.get((row.dataset, row.dataset_lang, row.backend, row.model_family))
        if base_i is None:
            continue
        row.baseline_level = rows[base_i].level
        a, b = counts[i], counts[base_i]
        position = {clip: j for j, clip in enumerate(b.ids)}
        pairs = [(j, position[clip]) for j, clip in enumerate(a.ids) if clip in position]
        if not pairs:
            continue
        ia = np.array([p[0] for p in pairs])
        ib = np.array([p[1] for p in pairs])
        row.paired_samples = len(pairs)
        row.delta_wer, row.delta_wer_ci_low, row.delta_wer_ci_high, row.delta_wer_p = paired_bootstrap(
            a.word_errors[ia], a.words[ia], b.word_errors[ib], b.words[ib])
        row.delta_cer, row.delta_cer_ci_low, row.delta_cer_ci_high, row.delta_cer_p = paired_bootstrap(
            a.char_errors[ia], a.chars[ia], b.char_errors[ib], b.chars[ib])


def collect_rows(results_dir: Path, registry_dir: Path = DEFAULT_REGISTRY_DIR) -> tuple[list[SummaryRow], list[str]]:
    languages = load_registry(registry_dir).languages
    groups, warnings = _group_records(results_dir)
    rows, counts = [], {}
    for key, group in groups.items():
        counts[len(rows)] = utterance_counts(group.records)
        rows.append(_summary_row(key, group, counts[len(rows)], languages))
    _add_baseline_deltas(rows, counts)
    order = sorted(range(len(rows)), key=lambda i: sort_key(rows[i]))
    return [rows[i] for i in order], warnings


def _format_cell(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.{digits}f}"
    return "" if value is None else str(value)


def write_csv(rows: Sequence[SummaryRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            values = asdict(row)
            writer.writerow({name: _format_cell(values[name]) for name in CSV_FIELDS})


def _table_layout(rows: Sequence[SummaryRow]) -> tuple[list[str], list[tuple[str, str, str]], dict]:
    languages = sorted({row.dataset_lang for row in rows})
    configs = sorted({(row.backend, row.model_family, row.level) for row in rows},
                     key=lambda c: (c[0], c[1], _level_rank(c[2])))
    cells = {(row.backend, row.model_family, row.level, row.dataset_lang): row for row in rows}
    return languages, configs, cells


def write_model_level_language_table(rows: Sequence[SummaryRow], csv_path: Path, md_path: Path) -> None:
    """Primary metric per model × level (rows) × language (columns), plus the mean over languages."""
    languages, configs, cells = _table_layout(rows)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["backend", "model", "level", "metric", *languages, "mean"])
        for backend, family, level in configs:
            values = [cells.get((backend, family, level, lang)) for lang in languages]
            scores = [getattr(r, r.primary_metric) if r else math.nan for r in values]
            metric = values[0].primary_metric if values[0] else "wer"
            mean = float(np.nanmean(scores)) if not all(math.isnan(s) for s in scores) else math.nan
            writer.writerow([backend, family, level, metric, *(_format_cell(s) for s in scores), _format_cell(mean)])

    lines = [
        "| Model | Level | " + " | ".join(languages) + " |",
        "|---|---|" + "---|" * len(languages),
    ]
    for backend, family, level in configs:
        cells_text = []
        for lang in languages:
            row = cells.get((backend, family, level, lang))
            if row is None:
                cells_text.append("–")
                continue
            metric = row.primary_metric
            value, low, high = getattr(row, metric), getattr(row, f"{metric}_ci_low"), getattr(row, f"{metric}_ci_high")
            cells_text.append(f"{100 * value:.1f} ({100 * low:.1f}–{100 * high:.1f})")
        lines.append(f"| {family} | {level} | " + " | ".join(cells_text) + " |")
    md_path.write_text(
        "Primary metric (WER unless the language is not space-delimited), %, with bootstrap 95% CI.\n\n"
        + "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _rows_by_language(rows: Sequence[SummaryRow]) -> dict[tuple[str, str], list[SummaryRow]]:
    by_language: dict[tuple[str, str], list[SummaryRow]] = defaultdict(list)
    for row in rows:
        by_language[(row.dataset, row.dataset_lang)].append(row)
    return by_language


def _plot_accuracy(rows: list[SummaryRow], labels: list[str], title: str, width: float, path: Path) -> None:
    x = np.arange(len(rows))
    wer = np.array([row.wer for row in rows], dtype=float)
    cer = np.array([row.cer for row in rows], dtype=float)
    wer_err = np.abs(np.array([[r.wer - r.wer_ci_low, r.wer_ci_high - r.wer] for r in rows], dtype=float).T)
    cer_err = np.abs(np.array([[r.cer - r.cer_ci_low, r.cer_ci_high - r.cer] for r in rows], dtype=float).T)
    fig, ax = plt.subplots(figsize=(width, 5))
    wer_bars = ax.bar(x - 0.2, wer, 0.4, yerr=wer_err, capsize=2, label="WER", color="#4c78a8")
    cer_bars = ax.bar(x + 0.2, cer, 0.4, yerr=cer_err, capsize=2, label="CER", color="#f58518")
    ax.bar_label(wer_bars, fmt="%.3f", fontsize=7, padding=2)
    ax.bar_label(cer_bars, fmt="%.3f", fontsize=7, padding=2)
    top = np.nanmax(np.concatenate([wer + np.nan_to_num(wer_err[1]), cer + np.nan_to_num(cer_err[1])]))
    ax.set_ylim(0, max(1e-3, float(top)) * 1.15)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("error rate (corpus-level, 95% CI, lower is better)")
    primary = rows[0].primary_metric.upper()
    ax.set_title(f"{title}: accuracy (primary metric: {primary})")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_speed(rows: list[SummaryRow], labels: list[str], title: str, width: float, path: Path) -> None:
    x = np.arange(len(rows))
    rtfx = np.array([row.rtfx for row in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(width, 4.5))
    bars = ax.bar(x, rtfx, 0.6, color="#1b9e77")
    ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("RTFx (audio s / compute s, higher is faster)")
    ax.set_title(f"{title}: speed")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_plots(rows: Sequence[SummaryRow], plots_dir: Path) -> list[Path]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for (dataset, dataset_lang), language_rows in sorted(_rows_by_language(rows).items()):
        language_rows = sorted(language_rows, key=sort_key)
        labels = [f"{row.model_family}\n{row.level}" for row in language_rows]
        width = max(6.0, 1.1 * len(language_rows) + 2)
        title = f"{dataset} {dataset_lang} ({language_rows[0].language_name})"

        accuracy_path = plots_dir / f"{dataset}_{dataset_lang}_accuracy.png"
        speed_path = plots_dir / f"{dataset}_{dataset_lang}_speed.png"
        _plot_accuracy(language_rows, labels, title, width, accuracy_path)
        _plot_speed(language_rows, labels, title, width, speed_path)
        written += [accuracy_path, speed_path]
    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--dataset", help="dataset key in configs/datasets.yaml (default: its only entry)")
    p.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    p.add_argument("--csv", type=Path, help="default: <results-dir>/<dataset>/summary.csv")
    p.add_argument("--plots-dir", type=Path, help="default: <results-dir>/<dataset>/plots")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        dataset = args.dataset or load_registry(args.registry_dir).default_dataset
        dataset_dir = args.results_dir / dataset
        rows, warnings = collect_rows(dataset_dir, args.registry_dir)
    except (ConfigError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for warning in warnings:
        print(f"[warn] {warning}", file=sys.stderr)
    if not rows:
        print(f"No results found under {dataset_dir}. Run edge-speech-eval first.", file=sys.stderr)
        return 1

    csv_path = args.csv or dataset_dir / "summary.csv"
    write_csv(rows, csv_path)
    print(f"Saved summary CSV: {csv_path} ({len(rows)} rows)")
    table_csv = csv_path.parent / "table_model_level_language.csv"
    table_md = csv_path.parent / "table_model_level_language.md"
    write_model_level_language_table(rows, table_csv, table_md)
    print(f"Saved model × level × language table: {table_csv}, {table_md}")
    if args.no_plots:
        return 0
    for path in render_plots(rows, args.plots_dir or dataset_dir / "plots"):
        print(f"Saved plot: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
