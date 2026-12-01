"""Validation 1: re-run a stratified sample of Singh et al.'s ACL papers through OpenAlex and compare with their
Semantic Scholar-derived data (same papers, paired). Usage: python src/acl_via_openalex.py [n_per_year]
Writes data/raw/acl_oa_sample.json (resumable) and data/clean/acl_paired.parquet."""
import csv, json, random, sys, time
from pathlib import Path
sys.path.insert(0, "src")
import openalex as oa

D = "external/CitationalAmnesia/dataset/"
OUT = Path("data/raw/acl_oa_sample.json")
csv.field_size_limit(10**9)


def main(n_per_year=25):
    p2r = {r[0]: r[1:] for r in csv.reader(open(D + "s2_paper_keys_for_references.csv"))}
    det = json.load(open(D + "s2_paper_keys_to_paper_details.json"))
    random.seed(7)
    cand = {}
    for pid in p2r:
        d = det.get(pid)
        if d and d.get("acl") and d.get("year") not in (None, "None") and 1995 <= int(d["year"]) <= 2021 and len(p2r[pid]) >= 5:
            cand.setdefault(int(d["year"]), []).append(pid)
    sample = [p for y in sorted(cand) for p in random.sample(cand[y], min(n_per_year, len(cand[y])))]
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    for k, pid in enumerate(sample):
        if pid in done:
            continue
        d = det[pid]
        year = int(d["year"])
        try:
            w = None
            aid = (d.get("url") or "").rsplit("/", 1)[-1]
            if aid and year >= 2016:
                w = oa.work_by_doi(f"10.18653/v1/{aid}")
            if w is None:
                w = oa.work_by_title(d["title"], year)
            rec = {"matched": w is not None}
            if w:
                refs = oa.works_by_ids(w.get("referenced_works") or [])
                rec.update(oa_id=w["id"], oa_year=w.get("publication_year"), oa_cited=w.get("cited_by_count"),
                           oa_refs=[{"id": i, "year": (refs.get(i) or {}).get("publication_year"), "title": (refs.get(i) or {}).get("title")}
                                    for i in w.get("referenced_works") or []])
        except oa.BudgetExhausted:
            OUT.write_text(json.dumps(done)); print('STOP: OpenAlex budget exhausted; add .oakey and re-run'); raise
        except Exception as e:  # network/API failure: do not record, so a re-run retries this paper
            print("skip", pid, repr(e)[:80], flush=True)
            time.sleep(10)
            continue
        done[pid] = rec
        if k % 10 == 0:
            OUT.write_text(json.dumps(done)); print(k, len(sample), flush=True)
        time.sleep(0.15)
    OUT.write_text(json.dumps(done))
    print("done", len(done), "matched", sum(v["matched"] for v in done.values()))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 25)
