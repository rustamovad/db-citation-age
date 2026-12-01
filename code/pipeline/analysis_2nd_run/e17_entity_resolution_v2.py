"""Entity resolution of OLD cited works (AoC >= 10) for Q3: records -> works.
Stage 1 (--fetch): DOIs of the OpenAlex cited records (works?filter=openalex_id:..., 100 per call) -> data/raw/oa_cited_doi.json (resumable)
Stage 2: cluster key per cited record: DOI if known; else normalised title (>= 2 words or >= 8 chars, not generic); else the record id.
         Optional fuzzy pass over title keys (rapidfuzz token_sort_ratio >= 93, same block, years within 3) -> 2nd_run_of_improving/data/cited_work_map_v2.parquet
Reports the effect of each step (2nd_run_of_improving/results/e17_er_comparison_v2.csv) and a sample of fuzzy merges for hand checking (2nd_run_of_improving/results/e17_er_fuzzy_sample_v2.csv).
Usage: python src/entity_resolution.py --fetch ; python src/entity_resolution.py"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, "src")  # run from project root
CACHE = Path("data/raw/oa_cited_doi.json")
GENERIC = {"introduction", "preface", "foreword", "editorial", "keynote", "panel", "tutorial", "abstract", "references", "index", "untitled", "erratum", "errata", "book review", "bibliography", "discussion", "comments", "invited talk"}
normt = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""


def old_records():
    c = pd.read_parquet("data/clean/citations.parquet", columns=["citing_pid", "cited_id", "cited_year", "cited_title", "aoc", "source"])
    p = pd.read_parquet("data/clean/papers.parquet", columns=["dblp_key", "track", "venue"])
    p = p[(p.track == "main")]   # v2: CIDR included
    return c[(c.aoc >= 10) & c.citing_pid.isin(p.dblp_key)]


def fetch():
    import openalex as oa
    old = old_records()
    ids = sorted({i for i in old.cited_id if str(i).startswith("https://openalex.org/W")})
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [i for i in ids if i not in cache]
    print(len(ids), "OpenAlex cited records;", len(todo), "to fetch", flush=True)
    for k in range(0, len(todo), 100):
        part = todo[k:k + 100]
        got = oa.works_by_ids(part, select="id,doi")
        for i in part:
            cache[i] = (got.get(i) or {}).get("doi")
        if (k // 100) % 20 == 0:
            CACHE.write_text(json.dumps(cache)); print(k, len(todo), flush=True)
    CACHE.write_text(json.dumps(cache))


def stats(key, name):
    cn = key.value_counts()
    return dict(step=name, distinct_works=len(cn), cited_once=(cn == 1).mean(), top1pct=cn.head(max(1, len(cn) // 100)).sum() / cn.sum(), top10pct=cn.head(len(cn) // 10).sum() / cn.sum())


def main():
    from rapidfuzz import fuzz, process
    old = old_records().copy()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    doi = old.cited_id.map(lambda i: (cache.get(i) or "").replace("https://doi.org/", "").lower() or (i.lower() if str(i).startswith("10.") else None))
    old["doi"] = doi
    old["t"] = old.cited_title.map(normt)
    ok = old.t.map(lambda t: bool(t) and t not in GENERIC and (len(t.split()) >= 2 or len(t) >= 8) and len(t) >= 6)
    rec = old.cited_id
    k_doi = np.where(old.doi.notna(), "D:" + old.doi.fillna(""), rec)
    k_title = np.where(ok, "T:" + old.t, rec)
    k_both = np.where(old.doi.notna(), "D:" + old.doi.fillna(""), k_title)
    rows = [stats(pd.Series(rec.values), "records"), stats(pd.Series(k_doi), "DOI only"), stats(pd.Series(k_title), "title only (v2 report)"), stats(pd.Series(k_both), "DOI, else title")]
    # DOI and title keys can describe one work (one source gives the DOI, another only the title): link title keys to the DOI of their records
    t2d = old[old.doi.notna() & ok].groupby("t").doi.agg(lambda s: s.value_counts().index[0])
    k_link = np.where(old.doi.notna(), "D:" + old.doi.fillna(""), np.where(ok & old.t.isin(t2d.index), "D:" + old.t.map(t2d).fillna(""), k_title))
    rows.append(stats(pd.Series(k_link), "DOI, title linked to DOI"))
    # fuzzy pass on the remaining title clusters
    tk = pd.Series(k_link, index=old.index)
    tc = old[tk.str.startswith("T:")].groupby(tk[tk.str.startswith("T:")]).agg(t=("t", "first"), y=("cited_year", lambda s: s.mode().iloc[0]), n=("t", "size"))
    tc = tc[~tc.t.str.match(r"^(proceedings|advances in neural|overview of|in proceedings)")]   # volumes of a series differ only by an ordinal/year: never merge those
    tc["block"] = tc.t.str.split().str[:2].str.join(" ")
    tc["nums"] = tc.t.map(lambda t: frozenset(w for w in t.split() if any(ch.isdigit() for ch in w)))   # numbers (editions, volumes, years) must be identical
    parent = {}
    pairs = []
    for b, g in tc.groupby("block"):
        if len(g) < 2 or len(g) > 3000:
            continue
        titles = g.t.tolist(); keys = g.index.tolist(); ys = g.y.values; nums = g.nums.tolist()
        sim = process.cdist(titles, titles, scorer=fuzz.token_sort_ratio, score_cutoff=93, workers=1)
        for i, j in zip(*np.nonzero(np.triu(sim, 1))):
            if abs(ys[i] - ys[j]) <= 3 and nums[i] == nums[j]:
                a, bb = keys[i], keys[j]
                while a in parent: a = parent[a]
                while bb in parent: bb = parent[bb]
                if a != bb:
                    big, small = (a, bb) if tc.n[a] >= tc.n[bb] else (bb, a); parent[small] = big
                pairs.append((titles[i], titles[j], int(ys[i]), int(ys[j]), float(sim[i, j])))
    def root(k):
        while k in parent: k = parent[k]
        return k
    k_fuzzy = tk.map(lambda k: root(k) if k.startswith("T:") else k)
    rows.append(stats(k_fuzzy, "DOI + title + fuzzy (>= 93)"))
    pd.DataFrame(rows).to_csv("2nd_run_of_improving/results/e17_er_comparison_v2.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
    smp = pd.DataFrame(pairs, columns=["title_a", "title_b", "year_a", "year_b", "score"]).drop_duplicates(["title_a", "title_b"])
    smp.sample(min(60, len(smp)), random_state=1).sort_values("score").to_csv("2nd_run_of_improving/results/e17_er_fuzzy_sample_v2.csv", index=False)
    print("fuzzy pairs", len(smp), "clusters merged by fuzzy", len(parent))
    old["work_key"] = k_fuzzy.values; old["work_key_nofuzzy"] = k_link
    old[["citing_pid", "cited_id", "work_key", "work_key_nofuzzy"]].to_parquet("2nd_run_of_improving/data/cited_work_map_v2.parquet")


if __name__ == "__main__":
    fetch() if "--fetch" in sys.argv else main()
