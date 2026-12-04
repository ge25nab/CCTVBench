#!/usr/bin/env python3
# coding: utf-8

import os
import sys
import json
import argparse
from typing import Dict, Any, List, Tuple


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_qas_pairs(qas_path: str) -> List[Tuple[str, Dict[str, str], Dict[str, str]]]:
    data = load_json(qas_path)
    pairs = []
    root = data.get("contrastive_QA") or {}
    for cat, group in root.items():
        if not isinstance(group, dict):
            continue
        pos = group.get("positive") or {}
        neg = group.get("negative") or {}
        if not (isinstance(pos, dict) and isinstance(neg, dict)):
            continue
        if "q" in pos and "q" in neg:
            pairs.append((cat, pos, neg))
    return pairs


def build_validation_prompt(category: str, pos_q: str, neg_q: str) -> str:
    return f"""
You are a strict validator for contrastive Yes/No QA pairs used in dataset generation.

Task: Given two questions for the same category, determine if they are genuinely contrastive and mutually exclusive (one must be yes-true and the other no-false) while sharing the same sentence structure with only the minimal key term changed per category.

Category: {category}

Pair:
- Positive (Yes): {pos_q}
- Negative (No): {neg_q}

Validation criteria:
1) Same sentence structure, minimal change in the key term related ONLY to the category semantics.
2) Mutually exclusive truth conditions: they cannot both be true or both be false for the same scene.
3) No duplicates: the two questions must not be identical.
4) No ambiguous phrasing; avoid wording that could plausibly be both true.

Output STRICT JSON with fields:
{{
  "is_valid": true|false,
  "reasons": ["short reason 1", "short reason 2"],
  "suggested_fix": "one short suggestion to fix if invalid"
}}
""".strip()


def call_openai_validate(prompt: str, model: str, openai_key: str) -> Dict[str, Any]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = client.responses.create(
        model=model,
        input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
        temperature=0,
        max_output_tokens=800,
    )
    raw = resp.output_text
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        s = raw.find("{")
        e = raw.rfind("}")
        if s >= 0 and e > s:
            return json.loads(raw[s:e+1])
        raise


def validate_file(qas_path: str, model: str, openai_key: str) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "file": qas_path,
        "results": [],
        "all_valid": True,
    }
    pairs = read_qas_pairs(qas_path)
    for category, pos, neg in pairs:
        pos_q = str(pos.get("q", ""))
        neg_q = str(neg.get("q", ""))
        prompt = build_validation_prompt(category, pos_q, neg_q)
        try:
            res = call_openai_validate(prompt, model=model, openai_key=openai_key)
        except Exception as e:
            res = {"is_valid": False, "reasons": [f"validator error: {e}"], "suggested_fix": "retry later"}
        ok = bool(res.get("is_valid"))
        report["all_valid"] = report["all_valid"] and ok
        report["results"].append({
            "category": category,
            "positive_q": pos_q,
            "negative_q": neg_q,
            "validation": res,
        })
    return report


def scan_and_validate(target: str, model: str, openai_key: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    if os.path.isfile(target):
        if target.endswith("contrasive_QAs.json"):
            results.append(validate_file(target, model, openai_key))
    else:
        for root, _, files in os.walk(target):
            for fn in files:
                if fn.endswith("contrasive_QAs.json"):
                    path = os.path.join(root, fn)
                    results.append(validate_file(path, model, openai_key))
    return results


def main():
    ap = argparse.ArgumentParser(description="Validate contrastive QA JSONs using OpenAI")
    ap.add_argument("--target", required=True, help="file or directory containing contrasive_QAs.json")
    ap.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name")
    ap.add_argument("--out", type=str, default=None, help="optional output summary JSON path")
    args = ap.parse_args()

    openai_key = os.environ.get("OPENAI_API_KEY")
    if not openai_key:
        raise RuntimeError("OPENAI_API_KEY not set")

    results = scan_and_validate(args.target, model=args.model, openai_key=openai_key)

    # write per-file report next to source json
    for r in results:
        src = r.get("file")
        if not src:
            continue
        base_dir = os.path.dirname(src)
        out_path = os.path.join(base_dir, "contrastive_validation_report.json")
        save_json(out_path, r)
        print(f"wrote report: {out_path} (all_valid={r.get('all_valid')})")

    if args.out:
        save_json(args.out, {"items": results})


if __name__ == "__main__":
    main()


