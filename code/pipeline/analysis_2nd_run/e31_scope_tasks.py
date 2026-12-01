"""E31: the four focused tasks (study selection of the mAoC paper). Run from project root.
 (1) Studies 1-2: where old references point: theory venues, systems venues, journals, other DB venues, outside DB (adjacent areas flagged), unknown. Uses recovered venues (e30) and venue-field labels (llm_labels).
 (2) Study 11: mean age (a) and old references per paper (b) by venue, 95% bands, vertical markers for documented SIGMOD / PODS reference-policy changes.
 (3) Study 12: total, old and recent references per paper at SIGMOD and PODS around the policy changes.
 (5) Study 5 support: share of references >= 20 years old next to mAoC."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c, catdefs as K
R = c.OUT + "results/"; F = c.OUT + "figures/"; L = c.OUT + "data/llm_labels/"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
PL = ["1990-99", "2000-09", "2010-19", "2020-25"]
THEORY, SYSTEMS, JOURN = {"PODS", "ICDT"}, {"SIGMOD", "VLDB", "ICDE", "EDBT", "CIDR"}, {"TODS", "VLDB Journal"}
# ---------------- (1) destinations
D = pd.read_parquet(c.OUT + "data/e18_pairs.parquet")
s2g = pd.read_parquet(L + "string_to_group.parquet").drop_duplicates("s").set_index("s").g
gl = pd.read_csv(L + "venue_groups_labelled.csv", keep_default_na=False, dtype={"g": str}).set_index("g")[["field", "vtype"]].replace("", np.nan)
# fix 2 (2026-11-20): venue strings that are source errors or book series, not venues. "Medical Entomology and Zoology" sits on unrelated books and datasets in the original OpenAlex data -> treated as unknown; book series -> unclear.
BAD_VENUE = {"medical entomology and zoology"}; BOOK_SERIES = ("wiley series in probability and statistics",)
# step 2 (2026-11-20): outlets identified by agents for old, titled works whose venue was unknown (e38). Field comes from the existing venue labels where the outlet string is known (lexicon), else from the agent; high and medium confidence only.
import re as _re
AG = pd.read_csv("2nd_run_of_improving/results/e38_agent_outlets_by_work_keyed.csv", keep_default_na=False)
AG = AG[AG.ident.astype(str) == "True"].drop_duplicates("key").set_index("key")
_key = D.cited_title.astype("string").str.lower().str.replace(r"\s+", " ", regex=True).str.strip() + "|" + D.cited_year.astype("Int64").astype("string")
_fill = D.cited_venue.isna() & _key.isin(AG.index)
D["agent_field"] = pd.Series([None] * len(D), index=D.index, dtype="object"); D["agent_fill"] = False
D["cited_venue"] = D.cited_venue.astype("object"); D.loc[_fill, "cited_venue"] = _key[_fill].map(AG.outlet).astype(object).values
D.loc[_fill, "agent_field"] = _key[_fill].map(AG.field_final).astype(object).values; D.loc[_fill, "agent_fill"] = True
_V9 = {"sigmod": "SIGMOD", "acm sigmod": "SIGMOD", "vldb": "VLDB", "pvldb": "VLDB", "proceedings of the vldb endowment": "VLDB", "icde": "ICDE", "pods": "PODS", "icdt": "ICDT", "edbt": "EDBT", "cidr": "CIDR", "tods": "TODS", "acm transactions on database systems": "TODS", "the vldb journal": "VLDB Journal", "vldb journal": "VLDB Journal"}
_ov = D.cited_venue.astype("string").str.lower().str.replace(r"[^a-z ]+", " ", regex=True).str.strip().map(_V9)
D.loc[_fill & D.venue9.isna(), "venue9"] = _ov[_fill & D.venue9.isna()]
print("agent-filled old pairs:", int(_fill.sum()), "of which to the nine venues:", int((_fill & _ov.notna()).sum()))
# step 3 (2026-11-21): outlets identified by agents from raw reference strings (Crossref/GROBID) for old references without title (e39/e40). Joined on (citing paper, work key).
_M = pd.read_parquet("2nd_run_of_improving/data/cited_work_map_v2.parquet").drop_duplicates("cited_id").set_index("cited_id").work_key
K3 = pd.read_csv("2nd_run_of_improving/results/e40_agent_outlets_rawstrings_keyed.csv", keep_default_na=False)
K3["citing_pid"] = K3.k.str.split("|").str[0]; K3["cid"] = K3.k.str.split("|", n=1).str[1]; K3["wk"] = K3.cid.map(_M).fillna(K3.cid)
K3 = K3.drop_duplicates(["citing_pid", "wk"]); K3["kk"] = K3.citing_pid + "|" + K3.wk; K3 = K3.set_index("kk")
_k3 = D.citing_pid + "|" + D.wk
_f3 = D.cited_venue.isna() & _k3.isin(K3.index)
D.loc[_f3, "cited_venue"] = _k3[_f3].map(K3.outlet).astype(object).values
D.loc[_f3, "agent_field"] = _k3[_f3].map(K3.field_final).astype(object).values; D.loc[_f3, "agent_fill"] = True
_ov3 = D.cited_venue.astype("string").str.lower().str.replace(r"[^a-z ]+", " ", regex=True).str.strip().map(_V9)
D.loc[_f3 & D.venue9.isna(), "venue9"] = _ov3[_f3 & D.venue9.isna()]
print("raw-string agent-filled old pairs:", int(_f3.sum()), "of which to the nine venues:", int((_f3 & _ov3.notna()).sum()))
_lc = D.cited_venue.astype("string").str.strip().str.lower()
D.loc[_lc.isin(BAD_VENUE).fillna(False), "cited_venue"] = np.nan
D["_s"] = D.cited_venue.astype("string").str.strip(); D["field"] = D._s.map(s2g).map(gl.field); D["vtype"] = D._s.map(s2g).map(gl.vtype)
D.loc[D.agent_fill & D.agent_field.isin(["D","A","N"]), "field"] = D.agent_field[D.agent_fill & D.agent_field.isin(["D","A","N"])]
D.loc[_lc.isin(BOOK_SERIES).fillna(False), "field"] = "U"
def dest(r):
    v = r.venue9
    if isinstance(v, str):
        return "Theory venues" if v in THEORY else "Systems venues" if v in SYSTEMS else "Journals (TODS, VLDB J.)"
    if r.field == "D": return "Other DB venues"
    if r.field == "A": return "Adjacent areas"   # fix 1: data mining, web, IR venues were inside "Outside DB"
    if r.field == "N": return "Outside DB"
    if r.field == "U": return "Unclear (books, preprints, general)"
    if isinstance(r.cited_venue, str) and r.cited_venue.strip():   # venue string but not in the labelled top groups: keyword rules
        k = K.cat(r.cited_venue); return "Other DB venues" if k == "Other database/data management" else "Unclear (books, preprints, general)" if k in ("Other", "General CS venues, books and preprints") else "Outside DB"
    return "Unknown venue"
D["dest"] = [dest(r) for r in D[["venue9", "field", "cited_venue"]].itertuples()]
D["adjacent"] = D.field == "A"
D[["citing_pid", "wk", "venue", "comm", "period", "citing_year", "aoc", "cited_year", "w_title", "cited_title", "cited_venue", "dest", "field"]].to_parquet(c.OUT + "data/e31_pairs_dest.parquet")
ORD = ["Theory venues", "Systems venues", "Journals (TODS, VLDB J.)", "Other DB venues", "Adjacent areas", "Outside DB", "Unclear (books, preprints, general)", "Unknown venue"]
t1 = pd.crosstab([D.comm, D.period], D.dest, normalize="index")[ORD].round(3); t1.to_csv(R + "e31_destinations_comm_period.csv"); print("(1) destinations of old references\n", (t1 * 100).round(1).to_string())
kn = D[~D.dest.isin(["Unclear (books, preprints, general)", "Unknown venue"])]; t1k = pd.crosstab([kn.comm, kn.period], kn.dest, normalize="index")[ORD[:6]].round(3); t1k.to_csv(R + "e31_destinations_known_only.csv")
print("inside DB (theory+systems+journals+other DB) among classified:\n", (t1k[ORD[:4]].sum(axis=1) * 100).round(1).to_string())
print("adjacent areas (data mining/IR/web) share of old pairs by community/period:\n", (D.groupby(["comm", "period"]).adjacent.mean() * 100).round(1).to_string())
t2 = pd.crosstab(D[D.period.isin(["2010-19", "2020-25"])].venue, D[D.period.isin(["2010-19", "2020-25"])].dest, normalize="index")[ORD].round(3); t2.to_csv(R + "e31_destinations_by_citing_venue_2010_25.csv"); print("by citing venue 2010-25\n", (t2 * 100).round(1).to_string())
col = ["#5b2a86", "#d95f02", "#1b7837", "#e0a030", "#8aa6c1", "#777777", "#cfcfcf", "#f4f4f4"]
fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.35, 1]})
x = 0; ticks = []; labs = []
for cm in ["Theory", "Systems", "Journals"]:
    for pe in PL:
        b = 0
        for k, cl in zip(ORD, col):
            v = t1.loc[(cm, pe), k] * 100; ax[0].bar(x, v, .8, bottom=b, color=cl, edgecolor="white", lw=.4, label=k if (x == 0) else None)
            if v > 6: ax[0].text(x, b + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if k in ORD[:3] or k == "Outside DB" else "black")
            b += v
        ticks.append(x); labs.append(pe[:4] + ("s" if pe != "2020-25" else "-25")); x += 1
    x += .6
ax[0].set_xticks(ticks); ax[0].set_xticklabels(labs, fontsize=7.5)
for xx, cm in [(1.5, "Theory venues"), (6.1, "Systems venues"), (10.7, "Journals")]: ax[0].text(xx, -13, "citing: " + cm, ha="center", fontsize=9.5, fontweight="bold")
ax[0].set_ylabel("% of old references"); ax[0].set_ylim(0, 100); ax[0].set_title("(a) Where old references point, by citing community", loc="left", fontsize=10.5)
h, l = ax[0].get_legend_handles_labels(); ax[0].legend(h, l, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=4)
vo = ["PODS", "ICDT", "SIGMOD", "VLDB", "ICDE", "EDBT", "CIDR", "TODS", "VLDB Journal"]; m = t2.reindex(vo) * 100; b = np.zeros(len(vo))
for k, cl in zip(ORD, col):
    ax[1].barh(range(len(vo)), m[k], left=b, color=cl, edgecolor="white", lw=.4); b += m[k].values
ax[1].set_yticks(range(len(vo))); ax[1].set_yticklabels(vo); ax[1].invert_yaxis(); ax[1].set_xlabel("% of old references, 2010-25"); ax[1].set_title("(b) By citing venue", loc="left", fontsize=10.5)
fig.suptitle("Theory venues draw on outside-DB work and on their own; systems venues cite systems venues first", x=.01, ha="left", fontsize=11.5); fig.savefig(F + "f_study12_destinations.png", dpi=200, bbox_inches="tight"); fig.savefig(F + "f_study12_destinations.pdf", bbox_inches="tight"); plt.close(fig)
# ---------------- paper-level tables
P, CC = c.load_db(); P = P.reset_index(drop=True)
CC["band"] = np.where(CC.aoc <= 2, "recent", np.where(CC.aoc <= 9, "middle", "old"))
B = CC.groupby(["citing_pid", "band"]).size().unstack(fill_value=0).rename(columns={"old": "old_n", "recent": "rec_n", "middle": "mid_n"})
P = P.merge(B, left_on="pid", right_index=True, how="left").fillna({"rec_n": 0, "mid_n": 0, "old_n": 0}); P = P.rename(columns={"old": "old_share", "rec_n": "recent"})
agey = CC.assign(a20=CC.aoc >= 20).groupby("citing_pid").a20.mean(); P["a20"] = P.pid.map(agey)
# ---------------- (2) Study 11
colr = {"PODS": "#5b2a86", "ICDT": "#a77fd0", "TODS": "#1b7837", "VLDB Journal": "#7fbf7b", "SIGMOD": "#d95f02", "VLDB": "#555555", "ICDE": "#c9a227", "EDBT": "#e08fb0", "CIDR": "#2c7fb8"}
band = {"PODS", "ICDT", "SIGMOD", "TODS", "VLDB Journal"}
def series(v, fld):
    d = P[P.venue == v]; out = []
    for y in range(1990, 2026):
        w = d[d.year.between(y - 1, y + 1)]
        if (d.year == y).sum() < 15 or len(w) < 15: continue
        mm = w[fld].mean(); se = w[fld].std() / np.sqrt(len(w)); out.append((y, mm, mm - 1.96 * se, mm + 1.96 * se))
    return pd.DataFrame(out, columns=["year", "m", "lo", "hi"]).set_index("year")
MARK = [(2015, "#d95f02", "-", "SIGMOD 2015: references + appendix may use 4 extra pages"), (2020, "#d95f02", "--", "SIGMOD 2020: unlimited bibliography"), (2022, "#5b2a86", "--", "PODS 2022: unlimited references")]
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
for a, fld, ttl in [(ax[0], "maoc", "(a) Mean age of references (years)"), (ax[1], "old_n", "(b) Old references (10+ years) per paper")]:
    for v in colr:
        s = series(v, fld)
        a.plot(s.index, s.m, color=colr[v], lw=2.2 if v in band else 1.1, alpha=1 if v in band else .7)
        if v in band: a.fill_between(s.index, s.lo, s.hi, color=colr[v], alpha=.13, lw=0)
        a.text(s.index[-1] + .3, s.m.iloc[-1], v, color=colr[v], fontsize=8.5, va="center", fontweight="bold" if v in band else "normal")
    for yv, cl, ls, _ in MARK: a.axvline(yv, color=cl, ls=ls, lw=1, alpha=.8)
    a.set_title(ttl, loc="left", fontsize=10.5); a.set_xlim(1990, 2031); a.set_xticks([1990, 2000, 2010, 2020]); a.set_xlabel("Year (3-year moving average; years with fewer than 15 papers left out)", fontsize=8)
y0 = ax[1].get_ylim()[1]
for yv, cl, ls, t in MARK: ax[1].text(yv - .4, y0 * .985, t.split(":")[0], rotation=90, va="top", ha="right", fontsize=7.5, color=cl)
fig.suptitle("Theory venues cite older work; SIGMOD's old references per paper rise close to PODS's", x=.01, ha="left", fontsize=11.5)
fig.text(.01, -.03, "Vertical lines: documented changes in the reference-list rules of the call for papers (SIGMOD 2015 solid, SIGMOD 2020 dashed, PODS 2022 purple dashed). Bands: 95% intervals for the bold venues.", fontsize=8)
fig.tight_layout(); fig.savefig(F + "f_venue_story_v4.png", dpi=200, bbox_inches="tight"); fig.savefig(F + "f_venue_story_v4.pdf", bbox_inches="tight"); plt.close(fig)
# ---------------- (3) Study 12
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); rows = []
for a, v, cl in [(ax[0], "SIGMOD", "#d95f02"), (ax[1], "PODS", "#5b2a86")]:
    for fld, nm, ls in [("n", "all references", "-"), ("old_n", "old (10+)", "--")]:
        for src, al in [("all", 1), ("oa", .45)]:
            d = P[(P.venue == v) & (P.year >= 2008)]; d = d if src == "all" else d[d.source == "oa"]
            s = d.groupby("year")[fld].mean(); cnt = d.groupby("year").size(); s = s[cnt >= 10]
            a.plot(s.index, s.values, color=cl, ls=ls, alpha=al, lw=2 if src == "all" else 1.2, label=f"{nm}" + ("" if src == "all" else ", OpenAlex-sourced only"))
    a.set_title(v, loc="left", fontsize=10.5); a.set_xticks([2010, 2015, 2020, 2025]); a.set_xlabel("Year"); a.set_ylabel("references per paper")
for yv, cl, ls, t in MARK:
    if cl == "#d95f02": ax[0].axvline(yv, color=cl, ls=ls, lw=1)
    else: ax[1].axvline(yv, color=cl, ls=ls, lw=1)
ax[0].axvline(2019, color="grey", ls=":", lw=1); ax[0].text(2018.8, ax[0].get_ylim()[1] * .97, "2019: 14 pages + 4", rotation=90, va="top", ha="right", fontsize=7.5, color="grey")
ax[0].legend(frameon=False, fontsize=7.5, loc="upper left"); fig.suptitle("References per paper around the policy changes", x=.01, ha="left", fontsize=11.5)
fig.tight_layout(); fig.savefig(F + "f_study12_bib_growth.png", dpi=200, bbox_inches="tight"); fig.savefig(F + "f_study12_bib_growth.pdf", bbox_inches="tight"); plt.close(fig)
def win(v, a, b, label): d = P[(P.venue == v) & P.year.between(a, b)]; return dict(venue=v, window=label, papers=len(d), refs=d.n.mean(), old_refs=d.old_n.mean(), recent_refs=d.recent.mean(), mAoC=d.maoc.mean(), old_share=d.old_n.sum() / d.n.sum())
W = pd.DataFrame([win("SIGMOD", 2012, 2014, "2012-14 (12 pages incl. references)"), win("SIGMOD", 2015, 2016, "2015-16 (12 + 4 refs/appendix)"), win("SIGMOD", 2017, 2018, "2017-18 (12 + 4)"), win("SIGMOD", 2019, 2019, "2019 (14 + 4)"), win("SIGMOD", 2020, 2021, "2020-21 (unlimited bibliography)"), win("SIGMOD", 2022, 2025, "2022-25 (unlimited bibliography)"),
                  win("PODS", 2017, 2019, "2017-19 (12 pages incl. bibliography)"), win("PODS", 2020, 2021, "2020-21 (12 pages incl. bibliography)"), win("PODS", 2022, 2025, "2022-25 (unlimited references)")]).round(2)
W.to_csv(R + "e31_policy_windows.csv", index=False); print("(3) references per paper by policy window\n", W.to_string(index=False))
Woa = pd.DataFrame([dict(venue=v, window=lab, papers=len(d), refs=d.n.mean(), old_refs=d.old_n.mean()) for v, lab, a, b in [("SIGMOD", "2012-14", 2012, 2014), ("SIGMOD", "2015-16", 2015, 2016), ("SIGMOD", "2019", 2019, 2019), ("SIGMOD", "2020-21", 2020, 2021), ("SIGMOD", "2022-25", 2022, 2025), ("PODS", "2020-21", 2020, 2021), ("PODS", "2022-25", 2022, 2025)] for d in [P[(P.venue == v) & P.year.between(a, b) & (P.source == "oa")]]]).round(2)
print("same, OpenAlex-sourced papers only\n", Woa.to_string(index=False)); Woa.to_csv(R + "e31_policy_windows_openalex_only.csv", index=False)
# ---------------- (5) Study 5 support
P["period"] = pd.cut(P.year, [1989, 1999, 2009, 2019, 2025], labels=PL); P["comm"] = P.venue.map({v: "Theory" for v in THEORY} | {v: "Systems" for v in SYSTEMS} | {v: "Journals" for v in JOURN})
t5 = P.groupby(["comm", "period"], observed=True).agg(mAoC=("maoc", "mean"), share_20plus=("a20", "mean"), old_share=("old_share", "mean")).round(3); t5["share_20plus"] *= 100; t5["old_share"] *= 100; t5.round(1).to_csv(R + "e31_mAoC_with_20plus_share.csv"); print("(5) mAoC next to the 20+ share (%)\n", t5.round(1).to_string())
