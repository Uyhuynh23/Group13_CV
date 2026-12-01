"""
Re-score every eval_test_*.json in a results dir from its saved (image_id, prediction, references)
triples, so each prediction is guaranteed to be scored against its own 5 references.

Usage (Colab):  python tools/rescore_results.py --results_dir /content/drive/MyDrive/Group13_CV_Data/results
Prints two scorings per file: (1) pure-Python tokenization, (2) Java PTBTokenizer (if available).
If both are ~10x higher than the numbers in the reports, the original metric step was misaligned.
"""
import argparse, glob, json, os, re, shutil, statistics
from collections import defaultdict
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge


def clean(t):
    t = re.sub(r"([.,!?;:\"'()])", r" \1 ", t.lower().strip())
    return re.sub(r"\s+", " ", t).strip() or "."


def score(gts, res):
    b, _ = Bleu(4).compute_score(gts, res, verbose=0)
    c, _ = Cider().compute_score(gts, res)
    r, _ = Rouge().compute_score(gts, res)
    return {"BLEU-1": b[0] * 100, "BLEU-4": b[3] * 100, "ROUGE-L": r * 100, "CIDEr": c * 100}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--out", default="rescored_metrics.json")
    a = ap.parse_args()
    rows = {}
    for f in sorted(glob.glob(os.path.join(a.results_dir, "eval_test_*.json"))):
        preds = json.load(open(f))["predictions"]
        gts = {p["image_id"]: [clean(r) for r in p["references"]] for p in preds}
        res = {p["image_id"]: [clean(p["prediction"])] for p in preds}
        out = {"python_tok": score(gts, res), "n": len(preds)}
        if shutil.which("java"):
            from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
            t = PTBTokenizer()
            g2 = t.tokenize({p["image_id"]: [{"caption": r} for r in p["references"]] for p in preds})
            r2 = t.tokenize({p["image_id"]: [{"caption": p["prediction"].replace("\r", " ") or "."}] for p in preds})
            out["ptb_tok"] = score(g2, r2)
        rows[os.path.basename(f)] = out
        print(os.path.basename(f), {k: round(v, 2) for k, v in out["python_tok"].items()})
    # aggregate mean +- std over seeds per (condition, decode)
    agg = defaultdict(list)
    for name, o in rows.items():
        m = re.match(r"eval_test_(.+?)_seed\d+_best_(beam5|greedy)\.json", name)
        if m:
            agg[(m.group(1), m.group(2))].append(o.get("ptb_tok", o["python_tok"]))
    print("\n=== mean ± std over seeds ===")
    for (cond, dec), lst in sorted(agg.items()):
        s = " | ".join(f"{k} {statistics.mean([x[k] for x in lst]):.2f}±{(statistics.stdev([x[k] for x in lst]) if len(lst) > 1 else 0):.2f}" for k in lst[0])
        print(f"{cond:<30} {dec:<6} n={len(lst)} | {s}")
    json.dump(rows, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
