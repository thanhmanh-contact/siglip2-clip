"""Chạy 10 truy vấn trên 2 mô hình, tính Hit@5, P@5, R@5, MRR, ghi results.csv."""
import csv
from statistics import mean
from retrieval import MODELS, PATHS, search


def metrics(ranked, relevant, k=5):
    hits = sum(i in relevant for i in ranked[:k])
    rr = next((1 / r for r, i in enumerate(ranked, 1) if i in relevant), 0.0)
    return hits / k, hits / len(relevant), rr


def main():
    with open("queries.csv", encoding="utf-8-sig") as f:
        queries = list(csv.DictReader(f))
    known = {p.stem for p in PATHS}
    for q in queries:
        q["rel"] = set((q["relevant_ids"] or "").split())
        if not q["rel"] or q["rel"] - known:
            raise SystemExit(f"{q['query_id']}: relevant_ids đang trống hoặc có ID không tồn tại.")

    rows, summary = [], {name: [] for name in MODELS}
    for q in queries:
        for name in MODELS:
            ranked = [r[0] for r in search(q["query"], name, k=len(PATHS))]
            p, r, rr = metrics(ranked, q["rel"])
            hit = int(p > 0)
            summary[name].append((hit, p, r, rr))
            rows.append([q["query_id"], q["query"], " ".join(sorted(q["rel"])), name,
                         " ".join(ranked[:5]), hit, f"{p:.2f}", f"{r:.2f}", f"{rr:.2f}"])

    with open("results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "query", "relevant_ids", "method", "top5", "Hit@5", "P@5", "R@5", "RR"])
        w.writerows(rows)
    for name, values in summary.items():
        hits, p, r, rr = zip(*values)
        total, n = sum(hits), len(hits)
        p, r, rr = mean(p), mean(r), mean(rr)
        print(f"{name}: Hit@5={total}/{n}  P@5={p:.3f}  R@5={r:.3f}  MRR={rr:.3f}")


if __name__ == "__main__":
    main()
