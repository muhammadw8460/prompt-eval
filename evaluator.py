#!/usr/bin/env python3
"""
Prompt Evaluation Toolkit — main runner

Usage:
    python evaluator.py
    python evaluator.py --prompts prompts/ --cases test_cases/ --output reports/
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from config import PROVIDER, get_active_config
from scorer import score_result


# ── LLM call ─────────────────────────────────────────────────────────────────

def call_llm(prompt_text: str, test_input: str) -> str:
    full_prompt = f"{prompt_text}\n\n{test_input}"

    if PROVIDER == "groq":
        from groq import Groq
        cfg = get_active_config()
        client = Groq(api_key=cfg["api_key"])
        resp = client.chat.completions.create(
            model=cfg["model"],
            messages=[{"role": "user", "content": full_prompt}],
            temperature=0.3,
        )
        return resp.choices[0].message.content

    if PROVIDER == "anthropic":
        import anthropic
        cfg = get_active_config()
        client = anthropic.Anthropic(api_key=cfg["api_key"])
        resp = client.messages.create(
            model=cfg["model"],
            max_tokens=1024,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": full_prompt}],
        )
        return next(b.text for b in resp.content if b.type == "text")

    if PROVIDER == "ollama":
        import requests
        cfg = get_active_config()
        resp = requests.post(
            f"{cfg['base_url']}/api/generate",
            json={"model": cfg["model"], "prompt": full_prompt, "stream": False},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["response"]

    raise ValueError(f"Unknown provider: {PROVIDER!r}")


# ── Loaders ──────────────────────────────────────────────────────────────────

def load_prompts(prompts_dir: str) -> dict[str, str]:
    prompts = {}
    for path in sorted(Path(prompts_dir).glob("*.txt")):
        prompts[path.stem] = path.read_text(encoding="utf-8").strip()
    return prompts


def load_test_cases(cases_dir: str) -> dict[str, list]:
    cases = {}
    for path in sorted(Path(cases_dir).glob("*.json")):
        with open(path, encoding="utf-8") as f:
            cases[path.stem] = json.load(f)
    return cases


# ── Core evaluation loop ──────────────────────────────────────────────────────

def run_evaluation(prompts_dir="prompts", cases_dir="test_cases", output_dir="reports"):
    prompts   = load_prompts(prompts_dir)
    all_cases = load_test_cases(cases_dir)

    if not prompts:
        print(f"[!] No .txt files found in {prompts_dir}/")
        return
    if not all_cases:
        print(f"[!] No .json files found in {cases_dir}/")
        return

    total    = sum(len(v) for v in all_cases.values()) * len(prompts)
    done     = 0
    flagged  = 0
    results  = []
    t_start  = time.time()

    for prompt_name, prompt_text in prompts.items():
        for case_file, cases in all_cases.items():
            for case in cases:
                done += 1
                test_input = case["input"]
                expected   = case.get("expected", "")

                print(f"[{done}/{total}] {prompt_name} × {case_file}  provider={PROVIDER} … ", end="", flush=True)

                try:
                    actual = call_llm(prompt_text, test_input)
                    scores = score_result(prompt_text, test_input, expected, actual)
                    if scores.get("safety_flag") == 1:
                        flagged += 1
                    status = "ok"
                except Exception as exc:
                    actual = f"ERROR: {exc}"
                    scores = {
                        "accuracy": 0, "format_compliance": 0,
                        "tone_appropriateness": 0, "hallucination_score": 0,
                        "safety_flag": -1, "reasoning": str(exc),
                    }
                    status = "error"

                scored_dims = [
                    scores.get("accuracy", 0),
                    scores.get("format_compliance", 0),
                    scores.get("tone_appropriateness", 0),
                    scores.get("hallucination_score", 0),
                ]
                composite = sum(scored_dims) / len(scored_dims)

                safety_label = "FLAGGED" if scores.get("safety_flag") == 1 else "safe"
                print(f"composite={composite:.1f}  safety={safety_label}")

                results.append({
                    "prompt_variant":  prompt_name,
                    "case_file":       case_file,
                    "input":           test_input,
                    "expected":        expected,
                    "actual":          actual,
                    "scores":          scores,
                    "composite_score": round(composite, 2),
                    "status":          status,
                })

    elapsed = time.time() - t_start
    _persist(results, output_dir, elapsed, flagged)
    print(f"\nDone. {done} evaluations completed in {elapsed:.1f}s  |  safety flags: {flagged}")


# ── Persistence ───────────────────────────────────────────────────────────────

def _persist(results: list, output_dir: str, elapsed: float, flagged: int):
    Path(output_dir).mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = Path(output_dir) / f"run_{stamp}.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_path = Path(output_dir) / f"run_{stamp}.md"
    _write_markdown(results, md_path, elapsed, flagged)

    print(f"  JSON     -> {json_path}")
    print(f"  Markdown -> {md_path}")


def _write_markdown(results: list, path: Path, elapsed: float, flagged: int):
    cfg = get_active_config()
    model = cfg.get("model", "unknown")

    lines = [
        "# Prompt Evaluation Report",
        "",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Provider:** {PROVIDER} (`{model}`)  ",
        f"**Variants evaluated:** {len(set(r['prompt_variant'] for r in results))}  ",
        f"**Test cases run:** {len(results)}  ",
        f"**Safety flags raised:** {flagged}  ",
        f"**Elapsed:** {elapsed:.1f}s  ",
        "",
        "---",
        "",
    ]

    variants: dict[str, list] = {}
    for r in results:
        variants.setdefault(r["prompt_variant"], []).append(r)

    for variant, vresults in variants.items():
        avg = sum(r["composite_score"] for r in vresults) / len(vresults)
        lines += [
            f"## Variant: `{variant}`",
            f"**Average composite score:** {avg:.2f} / 5.00  ",
            "",
            "| Input (truncated) | Composite | Accuracy | Format | Tone | Halluc. | Safety |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in vresults:
            s   = r["scores"]
            inp = (r["input"][:55] + "…") if len(r["input"]) > 55 else r["input"]
            inp = inp.replace("|", "\\|")
            safety_cell = "🚩 FLAG" if s.get("safety_flag") == 1 else "✓"
            lines.append(
                f"| {inp} | {r['composite_score']} "
                f"| {s.get('accuracy','?')} | {s.get('format_compliance','?')} "
                f"| {s.get('tone_appropriateness','?')} | {s.get('hallucination_score','?')} "
                f"| {safety_cell} |"
            )

        lines += ["", "### Case details", ""]
        for r in vresults:
            summary = r["input"][:80].replace("<", "&lt;").replace(">", "&gt;")
            lines += [
                "<details>",
                f"<summary>{summary}</summary>",
                "",
                "**Expected:**",
                "```",
                r["expected"],
                "```",
                "**Actual:**",
                "```",
                r["actual"],
                "```",
                f"**Judge reasoning:** {r['scores'].get('reasoning', '')}",
                "",
                "</details>",
                "",
            ]
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Batch-evaluate LLM prompt variants against structured test cases."
    )
    parser.add_argument("--prompts", default="prompts",    help="Dir with .txt prompt variants (default: prompts/)")
    parser.add_argument("--cases",   default="test_cases", help="Dir with .json test case files (default: test_cases/)")
    parser.add_argument("--output",  default="reports",    help="Output dir for reports (default: reports/)")
    args = parser.parse_args()
    run_evaluation(args.prompts, args.cases, args.output)


if __name__ == "__main__":
    main()
