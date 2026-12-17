#!/usr/bin/env python3
"""
Evaluation harness for the AI Literature Survey Generator.

Computes, per topic and overall:
  - Precision, Recall, F1 on the papers your system retrieves, against a
    hand-labelled gold set (this is the "did it find the right papers" metric)
  - ROUGE-L on the generated survey text, against a reference survey
    (this is the "does the writing cover the same ground" metric)

Pure standard library. No pip installs needed.

Files (all JSON, keys are topic names, must match across files):

  predictions.json  {"topic": ["Paper title one", "Paper title two"]}
  gold.json         {"topic": ["Paper title one", "Paper title three"]}
  generated.json    {"topic": "the full survey text your app produced"}
  references.json   {"topic": "a reference survey / abstract text"}

Usage:
  python evaluate.py predictions.json gold.json
  python evaluate.py predictions.json gold.json --generated generated.json --references references.json
  python evaluate.py predictions.json gold.json --threshold 0.8

Options:
  --threshold F   fuzzy title match cut-off, 0.0-1.0 (default 0.85). Titles are
                  compared after lowercasing and stripping punctuation, so
                  "Attention Is All You Need" and "attention is all you need."
                  match exactly; small wording differences need the fuzzy match.
  --markdown      print only the markdown tables (for pasting into a report)
"""

import argparse
import difflib
import json
import re
import sys


def normalise(title):
    """Lowercase, drop punctuation, collapse whitespace."""
    title = str(title).lower()
    title = re.sub(r"[^a-z0-9\s]", " ", title)
    return re.sub(r"\s+", " ", title).strip()


def tokens(text):
    return normalise(text).split()


def same_paper(a, b, threshold):
    """True if two titles refer to the same paper."""
    na, nb = normalise(a), normalise(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    return difflib.SequenceMatcher(None, na, nb).ratio() >= threshold


def match_sets(predicted, gold, threshold):
    """Greedy one-to-one matching. Returns (tp, fp, fn, matched_pairs)."""
    gold_left = list(gold)
    matched = []
    for p in predicted:
        for i, g in enumerate(gold_left):
            if same_paper(p, g, threshold):
                matched.append((p, g))
                gold_left.pop(i)
                break
    tp = len(matched)
    fp = len(predicted) - tp
    fn = len(gold) - tp
    return tp, fp, fn, matched


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def lcs_length(a, b):
    """Length of the longest common subsequence of two token lists."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(generated, reference):
    """ROUGE-L precision, recall, F1 over word tokens."""
    g, r = tokens(generated), tokens(reference)
    lcs = lcs_length(g, r)
    if not lcs:
        return 0.0, 0.0, 0.0
    p = lcs / len(g)
    rec = lcs / len(r)
    f = 2 * p * rec / (p + rec)
    return p, rec, f


def fmt(x):
    return f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("predictions")
    ap.add_argument("gold")
    ap.add_argument("--generated")
    ap.add_argument("--references")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    with open(args.predictions, encoding="utf-8") as f:
        predictions = json.load(f)
    with open(args.gold, encoding="utf-8") as f:
        gold = json.load(f)

    topics = [t for t in predictions if t in gold]
    missing = [t for t in predictions if t not in gold]
    if not topics:
        sys.exit("No topic names match between predictions.json and gold.json.")
    if missing and not args.markdown:
        print(f"Warning: {len(missing)} topic(s) in predictions have no gold set and were skipped: {missing}\n")

    rows = []
    sum_tp = sum_fp = sum_fn = 0
    for topic in topics:
        pred = predictions[topic]
        gld = gold[topic]
        tp, fp, fn, _ = match_sets(pred, gld, args.threshold)
        p, r, f1 = prf(tp, fp, fn)
        sum_tp += tp
        sum_fp += fp
        sum_fn += fn
        rows.append({"topic": topic, "tp": tp, "fp": fp, "fn": fn,
                     "precision": p, "recall": r, "f1": f1,
                     "n_pred": len(pred), "n_gold": len(gld)})

    micro_p, micro_r, micro_f1 = prf(sum_tp, sum_fp, sum_fn)
    macro_f1 = sum(row["f1"] for row in rows) / len(rows)

    out = []
    out.append("## Retrieval quality (papers found vs hand-labelled gold set)\n")
    out.append("| Topic | Predicted | Gold | TP | FP | FN | Precision | Recall | F1 |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        out.append("| {topic} | {n_pred} | {n_gold} | {tp} | {fp} | {fn} | {precision} | {recall} | {f1} |".format(
            topic=row["topic"], n_pred=row["n_pred"], n_gold=row["n_gold"],
            tp=row["tp"], fp=row["fp"], fn=row["fn"],
            precision=fmt(row["precision"]), recall=fmt(row["recall"]), f1=fmt(row["f1"])))
    out.append(f"| **Micro average** | {sum(len(predictions[t]) for t in topics)} | "
               f"{sum(len(gold[t]) for t in topics)} | {sum_tp} | {sum_fp} | {sum_fn} | "
               f"{fmt(micro_p)} | {fmt(micro_r)} | {fmt(micro_f1)} |")
    out.append(f"\nMacro-average F1 across {len(rows)} topic(s): **{fmt(macro_f1)}**\n")

    if args.generated and args.references:
        with open(args.generated, encoding="utf-8") as f:
            generated = json.load(f)
        with open(args.references, encoding="utf-8") as f:
            references = json.load(f)
        shared = [t for t in topics if t in generated and t in references]
        if shared:
            out.append("## Text overlap with a reference survey (ROUGE-L)\n")
            out.append("| Topic | ROUGE-L Precision | ROUGE-L Recall | ROUGE-L F1 |")
            out.append("|---|---|---|---|")
            total = 0.0
            for topic in shared:
                p, r, f1 = rouge_l(generated[topic], references[topic])
                total += f1
                out.append(f"| {topic} | {fmt(p)} | {fmt(r)} | {fmt(f1)} |")
            out.append(f"\nMean ROUGE-L F1 across {len(shared)} topic(s): **{fmt(total / len(shared))}**\n")
        elif not args.markdown:
            print("Note: --generated / --references had no topics in common with the gold set, "
                  "so ROUGE-L was skipped.\n")

    print("\n".join(out))
    if not args.markdown:
        print("\nHow to read this:")
        print("  Precision = of the papers your system returned, how many were actually relevant.")
        print("  Recall    = of the relevant papers that exist, how many your system found.")
        print("  F1        = harmonic mean of the two, the single headline number.")
        print("  ROUGE-L   = longest common word sequence with a reference survey; measures coverage, not truth.")


if __name__ == "__main__":
    main()
