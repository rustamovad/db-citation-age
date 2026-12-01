"""Venue x year table: papers on the venue website vs. usable reference lists, with the other statuses. Reuses final_accounting.py logic (runs it, then re-reads its objects)."""
import io, contextlib, runpy
import pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("1st_run_of_improving/src/final_accounting.py")
S, v, ok, d2k, NR = g["S"], g["v"], g["ok"], g["d2k"], g["NR"]
rows = []
for _, r in v.iterrows():
    if r.verdict in ("front_back_matter", "non_research_item", "duplicate_of_other_entry"): c = NR
    elif r.verdict == "real_paper_missing_from_dblp":
        k = d2k.get(str(r.doi).lower()); c = "1 Usable reference list" if (k and k in ok) else "6 Unresolved (to check)"
    else: c = "6 Unresolved (to check)"
    rows.append((r.venue, int(r.year), c))
X = pd.concat([S[["venue", "year", "cat"]].astype({"year": int}), pd.DataFrame(rows, columns=["venue", "year", "cat"])])
X = X.reset_index(drop=True); X["st"] = X.cat.str[0]
t = pd.crosstab([X.venue, X.year], X.st).reindex(columns=list("123456"), fill_value=0)
t.columns = ["usable", "no_list_by_nature", "publisher_only", "fetch_pending", "not_research", "unresolved"]
t.insert(0, "on_website", t.sum(axis=1)); t["usable_pct"] = (100 * t.usable / t.on_website).round(1)
t = t.reset_index(); t = t[(t.year >= 1990) & (t.year <= 2025)]
t.to_csv("1st_run_of_improving/results/venue_counts/FINAL_venue_year_status.csv", index=False)
tot = t.groupby("venue")[["on_website", "usable"]].sum(); print(tot.assign(pct=(100 * tot.usable / tot.on_website).round(1)).to_string(), t.on_website.sum(), t.usable.sum())
w = t.pivot(index="year", columns="venue", values="usable").fillna(0).astype(int); ww = t.pivot(index="year", columns="venue", values="on_website").fillna(0).astype(int)
cell = (ww.astype(str) + " / " + w.astype(str)).where(ww > 0, "–"); cell["ALL"] = ww.sum(axis=1).astype(str) + " / " + w.sum(axis=1).astype(str)
print(cell.to_string())
print("years outside 1990-2025 dropped:", len(X[(X.year < 1990) | (X.year > 2025)]))
