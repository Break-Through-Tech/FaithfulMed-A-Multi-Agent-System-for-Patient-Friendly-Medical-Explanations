"""Run the FaithfulMed pipeline over the frozen MTSamples set (data/mtsamples_baseline_outputs.csv).

From the repo root:
    python -m pipeline.run_batch --limit 3                  # test on 3 notes
    python -m pipeline.run_batch                            # all 50 notes, full pipeline
    python -m pipeline.run_batch --no-readability           # ablation: drop one agent
    python -m pipeline.run_batch --summarize-only           # rebuild the CSV/summary from saved results

Results are appended to data/pipeline_outputs_<tag>.jsonl after EVERY note, so a crash or Ctrl+C loses
nothing and a rerun skips notes that already succeeded. The scored table is written to
data/pipeline_results_<tag>.csv (it leaves out the original MTSamples text on purpose)
"""

import argparse
import asyncio
import inspect
import json
import re
import time
from pathlib import Path

import pandas as pd
import textstat

from .pipeline import run_pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "mtsamples_baseline_outputs.csv"
CHECKS = ("faithfulness", "omissions", "unsupported_additions", "reading_level")


def strip_markdown(text: str) -> str:
    """Baseline outputs are markdown; strip it so readability is measured on the words."""
    text = re.sub(r"\*\*|__|#+ ", "", text or "")
    return re.sub(r"(^|\s)\*\s", r"\1", text)

def for_scoring(text: str) -> str:
    """Strip markdown and turn bullet items into sentences so lists don't count as one giant sentence."""
    text = strip_markdown(text)
    return re.sub(r"\n\s*[*\-]\s+", ". ", text)


def grade_metrics(text: str) -> dict:
    text = for_scoring(text or "")
    if not text.strip():
        return {"flesch_kincaid": None, "smog": None, "word_count": 0}
    return {
        "flesch_kincaid": textstat.flesch_kincaid_grade(text),
        "smog": textstat.smog_index(text),
        "word_count": len(text.split()),
    }


def issue_counts(verdict) -> tuple[int, int]:
    """(all issues, high-severity issues) across the Verifier's four checks."""
    total = high = 0
    for key in CHECKS:
        for issue in ((verdict or {}).get(key) or {}).get("issues", []):
            total += 1
            high += issue.get("severity") == "high"
    return total, high


def make_tag(args) -> str:
    if args.tag:
        return args.tag
    flags = [
        name for name, on in [
            ("no_rag", args.no_rag), ("no_extractor", args.no_extractor),
            ("no_readability", args.no_readability), ("no_refine", args.no_refine),
            ("no_final_check", args.no_final_check),
        ] if on
    ]
    return "_".join(flags) or "full"


def load_done(jsonl_path: Path) -> dict:
    """Latest saved record per idx (later lines override earlier ones)."""
    records = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                records[rec["idx"]] = rec
    return records


async def process_row(idx, row, args, sem, lock, jsonl_path, accepts_verbose, counter, total):
    async with sem:
        record = {
            "idx": int(idx),
            "sample_name": row["sample_name"],
            "medical_specialty": row.get("medical_specialty"),
            "status": "failed",
            "config": make_tag(args),
        }
        started = time.time()
        for attempt in range(args.retries + 1):
            try:
                kwargs = dict(
                    grade=args.grade,
                    use_rag=not args.no_rag,
                    use_extractor=not args.no_extractor,
                    use_readability=not args.no_readability,
                    use_refine_loop=not args.no_refine,
                    final_check=not args.no_final_check,
                    max_iterations=args.max_iterations,
                )
                if accepts_verbose:
                    kwargs["verbose"] = False
                out = await run_pipeline(row["transcription"], **kwargs)
                record.update(
                    status="success",
                    final_text=out["final_text"],
                    atoms=out.get("atoms", []),
                    sources_used=out.get("sources_used", []),
                    refine_rounds=out.get("refine_rounds", 0),
                    loop_verdict=out.get("loop_verdict"),
                    final_verdict=out.get("final_verdict"),
                    verifier_history=out.get("verifier_history"),
                    fk_grade_before=out.get("fk_grade_before"),
                    fk_grade_after=out.get("fk_grade_after"),
                )
                record.pop("error", None)
                break
            except Exception as exc:  # keep going; the note is retried, then recorded as failed
                record["error"] = f"{type(exc).__name__}: {exc}"[:500]
                if attempt < args.retries:
                    await asyncio.sleep(60)  # let the per-minute quota recover
        record["latency_s"] = round(time.time() - started, 1)

        async with lock:
            with jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            counter[0] += 1
            print(
                f"[{counter[0]}/{total}] {record['status']:7s} {record['latency_s']:6.1f}s  "
                f"{record['sample_name']}"
                + (f"  ({record.get('error', '')[:80]})" if record["status"] == "failed" else ""),
                flush=True,
            )


def build_results(df: pd.DataFrame, jsonl_path: Path, csv_path: Path, grade: int) -> None:
    records = load_done(jsonl_path)
    rows = []
    for idx, rec in sorted(records.items()):
        base = df.loc[idx] if idx in df.index else None
        text = rec.get("final_text") or ""
        m = grade_metrics(text)
        issues, high = issue_counts(rec.get("final_verdict"))
        final_pass = (rec.get("final_verdict") or {}).get("overall_pass")
        rows.append({
            "idx": idx,
            "sample_name": rec["sample_name"],
            "medical_specialty": rec.get("medical_specialty"),
            "status": rec["status"],
            "simplified_output": text,
            "flesch_kincaid": m["flesch_kincaid"],
            "smog": m["smog"],
            "word_count": m["word_count"],
            "original_word_count": None if base is None else int(base.get("word_count", 0)),
            "meets_grade_target": None if m["flesch_kincaid"] is None else m["flesch_kincaid"] <= grade,
            "final_verifier_pass": final_pass,
            "final_issue_count": issues,
            "final_high_severity_issues": high,
            "refine_rounds": rec.get("refine_rounds"),
            "atoms": len(rec.get("atoms") or []),
            "fk_grade_before": rec.get("fk_grade_before"),
            "fk_grade_after": rec.get("fk_grade_after"),
            "latency_s": rec.get("latency_s"),
            "error": rec.get("error"),
        })
    results = pd.DataFrame(rows)
    results.to_csv(csv_path, index=False)

    ok = results[results["status"] == "success"]
    print(f"\nSaved {len(results)} rows to {csv_path}")
    print(f"Succeeded: {len(ok)}   Failed: {len(results) - len(ok)}")
    if ok.empty:
        return
    print("\nSUMMARY (pipeline)")
    print(f"  Mean Flesch-Kincaid grade:      {ok['flesch_kincaid'].mean():.2f}")
    print(f"  Outputs at grade <= {grade}:        {100 * ok['meets_grade_target'].mean():.0f}%   (target: >= 80%)")
    print(f"  Final Verifier pass rate:       {100 * ok['final_verifier_pass'].fillna(False).astype(bool).mean():.0f}%")
    print(f"  Mean refine rounds:             {ok['refine_rounds'].mean():.2f}")
    print(f"  Outputs with a high-severity issue: {100 * (ok['final_high_severity_issues'] > 0).mean():.0f}%")
    print(f"  Mean latency per note:          {ok['latency_s'].mean():.0f}s")

    if "simplified_transcription" in df.columns:  # single-prompt baseline, same notes
        base_fk = [
            textstat.flesch_kincaid_grade(for_scoring(t))
            for t in df.loc[ok["idx"], "simplified_transcription"].dropna()
        ]
        if base_fk:
            share = 100 * sum(g <= grade for g in base_fk) / len(base_fk)
            print("\nBASELINE (single prompt, same notes; markdown stripped, approximate)")
            print(f"  Mean Flesch-Kincaid grade:      {sum(base_fk) / len(base_fk):.2f}")
            print(f"  Outputs at grade <= {grade}:        {share:.0f}%")


async def main_async(args) -> None:
    tag = make_tag(args)
    jsonl_path = ROOT / "data" / f"pipeline_outputs_{tag}.jsonl"
    csv_path = ROOT / "data" / f"pipeline_results_{tag}.csv"

    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["transcription"]).reset_index(drop=True)
    if args.start or args.end:
        df = df.iloc[args.start:(args.end or None)]
    if args.limit:
        df = df.head(args.limit)

    if not args.summarize_only:
        done = {i for i, r in load_done(jsonl_path).items() if r["status"] == "success"}
        todo = [(i, row) for i, row in df.iterrows() if i not in done]
        print(f"Config '{tag}': {len(df)} notes, {len(done)} already done, {len(todo)} to run, "
              f"concurrency {args.concurrency}.")
        if todo:
            accepts_verbose = "verbose" in inspect.signature(run_pipeline).parameters
            sem = asyncio.Semaphore(args.concurrency)
            lock = asyncio.Lock()
            counter = [0]
            await asyncio.gather(*[
                process_row(i, row, args, sem, lock, jsonl_path, accepts_verbose, counter, len(todo))
                for i, row in todo
            ])

    build_results(df, jsonl_path, csv_path, args.grade)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=0, help="only the first N notes (smoke test)")
    p.add_argument("--start", type=int, default=0, help="first note index to run")
    p.add_argument("--end", type=int, default=0, help="stop before this note index (0 = to the end)")
    p.add_argument("--concurrency", type=int, default=2, help="notes processed at once")
    p.add_argument("--grade", type=int, default=8, help="target reading grade")
    p.add_argument("--retries", type=int, default=2, help="re-run a failed note this many times")
    p.add_argument("--max-iterations", type=int, default=2, help="Verifier/Refiner rounds")
    p.add_argument("--tag", default="", help="name for output files (default: derived from flags)")
    p.add_argument("--no-rag", action="store_true", help="ablation: no retrieval")
    p.add_argument("--no-extractor", action="store_true", help="ablation: no Extractor")
    p.add_argument("--no-readability", action="store_true", help="ablation: no Readability step")
    p.add_argument("--no-refine", action="store_true", help="ablation: no Verifier/Refiner loop")
    p.add_argument("--no-final-check", action="store_true", help="skip the final Verifier pass")
    p.add_argument("--summarize-only", action="store_true", help="rebuild CSV/summary from saved results")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()