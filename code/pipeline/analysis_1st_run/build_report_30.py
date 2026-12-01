"""Builds the report for 30.10: reports/Report_29.10.md + the second improvement-run sections (E5 recovery simulation, E6 three supplies, E7 BH / author effects / ML agreement,
E8 database sources and union bounds, validation sample, cap notes, symmetric NLP rebuild status) -> reports/Report_30.10.md and .html (same CSS as the earlier reports).
All numbers in the new tables are read from 1st_run_of_improving/results/*.csv, none is typed by hand."""
import base64, json, re
from pathlib import Path
import numpy as np, pandas as pd
import markdown

R = Path("1st_run_of_improving/results"); OUT = Path("1st_run_of_improving/reports")
s = (OUT / "Report_29.10.md").read_text()


def sub(old, new, count=1):
    global s
    assert s.count(old) >= 1, "anchor not found: " + old[:70]
    s = s.replace(old, new, count)


def before(anchor, text):
    sub(anchor, text + "\n" + anchor)


def mdtable(df):
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


f3 = lambda x: f"{x:.3f}"
f2 = lambda x: f"{x:.2f}"
ci = lambda e, lo, hi, f=f3: f"{f(e)} [{f(lo)}, {f(hi)}]"

e1 = json.load(open(R / "e2_cap30_headline.json"))
CAPNOTE = (f"> **Cap note.** Headline means use ages up to 100 years (our rule). Singh et al.'s rule drops ages above 30. Under the 30-year cap the per-paper means are "
           f"{e1['cap30']['db_paper_mean']:.2f} (databases) and {e1['cap30']['acl_paper_mean']:.2f} (NLP) instead of {e1['cap100']['db_paper_mean']:.2f} and {e1['cap100']['acl_paper_mean']:.2f}. "
           f"The database peak year is {e1['cap30']['db_peak_year']} under the cap and {e1['cap100']['db_peak_year']} under our rule; the NLP peak year is {e1['cap30']['acl_peak_year']} under both. "
           f"The cap shifts levels by about one year and no conclusion (Section 5.2b has both series).")

sub("version 4 (**Report for 29.10**), 29 October 2026.", "version 5 (**Report for 30.10**), 29–30 October 2026.")

# ------------------------------------------------------------------ what changed
s5 = pd.read_csv(R / "e5_recovery_s5_observed.csv"); s4 = pd.read_csv(R / "e5_recovery_s4_power.csv"); s3 = pd.read_csv(R / "e5_recovery_s3_gap.csv"); s1 = pd.read_csv(R / "e5_recovery_s1_grid.csv")
e6 = pd.read_csv(R / "e6_three_supplies.csv"); e8 = pd.read_csv(R / "e8_paired_sources.csv"); e7k = pd.read_csv(R / "e7_ml_agreement.csv"); e7e = pd.read_csv(R / "e7_ml_effect.csv")
bh = pd.read_csv(R / "e7_subfield_bh.csv"); afe = pd.read_csv(R / "e7_author_fe.csv"); ent = pd.read_csv(R / "e7_entrants.csv")
band = float(s4.est_change_mean.iloc[0])
sl = lambda f, sp: e6[(e6.what == "slope_change_after_2017") & (e6.field == f) & (e6.supply == sp)].iloc[0]
cs_ = e8[(e8.pair == "crossref - oa") & (e8.metric == "maoc")].iloc[0]; gr_ = e8[(e8.pair == "grobid - oa") & (e8.metric == "maoc")].iloc[0]
ul = e8[(e8.pair == "union_lo - oa") & (e8.metric == "maoc")].iloc[0]; uh = e8[(e8.pair == "union_hi - oa") & (e8.metric == "maoc")].iloc[0]

NEW_TOP = f"""## What changed since the report for 29.10 (second improvement run, 29–30 October)

| Change | Result |
|---|---|
| **Recovery simulation for the ageing rate λ** (Section 5.2c). Citations are generated from a known decay and a known supply; the Section 6.1b estimator is run with the right and with wrong supplies. | With the right supply λ is recovered without bias (SD 0.001–0.002). With a wrong supply it is off by 0.01–0.03, as large as λ itself (0.06): **levels of λ are not identified, but the NLP rise is.** An exponential error in the supply moves λ by exactly its own size (bias = −δ). |
| **All three supplies in one table, own field primary** (Section 6.1c). | The post-2017 slope change of λ is {ci(sl('ACL','field').est, sl('ACL','field').lo, sl('ACL','field').hi)} per year in NLP and {ci(sl('DB','field').est, sl('DB','field').lo, sl('DB','field').hi)} in databases with the own-field supply; the NLP value is {sl('ACL','field').est / band:.1f} times the largest spurious slope change a wrong supply can create ({band:.4f}); the database value is only {sl('DB','field').est / band:.1f} times it. |
| **Same database papers, different sources** (Section 6.5). | For papers with two lists, Crossref's list is {abs(cs_.est):.2f} years younger than OpenAlex's and GROBID's {abs(gr_.est):.2f}; the union of sources is {abs(ul.est):.2f}–{abs(uh.est):.2f} younger. OpenAlex-based database ages are somewhat too old, more so in the 2020s. |
| **Stratified validation sample** (Section 3.4b). | 192 papers (8 venues × 4 eras × 6) drawn; the sheet is ready for the hand count; scoring script written. |
| **Multiple testing over the 15 subfields** (Section 5.9b). | {int(bh.sig_effect_BH05.sum())} of 15 subfield effects survive Benjamini–Hochberg at 5%; {int(bh.sig_change_BH05.sum())} of 15 post-2019 changes do. |
| **Author fixed effects** (Section 5.8c). | The rise of mAoC from the 2010s to the 2020s is within authors, not a change of who publishes. |
| **ML flag agreement** (Section 6.3b). | Agreement between the title keywords and a reference-based flag is only fair (κ = {e7k[(e7k['sample'] == 'all') & (e7k.flag_a == 'title_ml') & (e7k.flag_b == 'ref_ml')].kappa.iloc[0]:.2f}), yet the ML effect on mAoC is −1.9 to −2.1 years under all three flags. |
| **30-year cap note** in every headline table. | See the note at the head of Sections 1, 5.2, 6.1 and 6.4. |
| **NLP rebuild** (Section 6.4). | Semantic Scholar live now complete (7,044 of 7,678 papers found, 5,104 with lists). OpenAlex lists for 5,047 papers are collected, their cited years wait for the budget reset. |

"""
before("## What changed since version 3 (improvement run of 28–29 October)", NEW_TOP)

# ------------------------------------------------------------------ cap notes
sub("## 1. Summary\n", "## 1. Summary\n\n" + CAPNOTE + "\n")
sub("### 5.2 Q2 — Mean age and share of old citations over time\n", "### 5.2 Q2 — Mean age and share of old citations over time\n\n" + CAPNOTE + "\n")
sub("### 6.1 N1 — Databases versus NLP\n", "### 6.1 N1 — Databases versus NLP\n\n" + CAPNOTE + "\n")
sub("### 6.4 N5 — Same-pipeline NLP rebuild (in progress)\n", "### 6.4 N5 — Same-pipeline NLP rebuild (in progress)\n\n" + CAPNOTE + "\n")

# ------------------------------------------------------------------ 3.4b validation sample
V = pd.read_csv("1st_run_of_improving/data/validation_sample.csv")
vs = V.groupby("source").size().to_dict()
before("### 3.5 What the new data runs achieved", f"""### 3.4b Stratified validation sample (drawn, to be counted by hand)

To put an interval on the error of the reference lists, `1st_run_of_improving/src/validation_sample.py` draws **{len(V)} papers: 8 venues × 4 eras (1990s, 2000s, 2010s, 2020s) × 6 papers**. Within each cell up to two papers per source group (OpenAlex, GROBID, Crossref plus Semantic Scholar-by-title) are taken first, so that the weaker sources are over-represented on purpose; weights (cell size ÷ drawn) restore the population in the scores. The draw has {vs.get('oa', 0)} OpenAlex, {vs.get('crossref', 0)} Crossref, {vs.get('grobid', 0)} GROBID and {vs.get('s2t', 0)} Semantic Scholar papers.

For each paper the sheet `1st_run_of_improving/data/validation_sample.csv` has our reference count, five of our references (year and title) and a DOI link. Two numbers are entered by hand: **the true length of the paper's own reference list** and **how many of the five listed references are in the paper with the right year**. `python 1st_run_of_improving/src/validation_sample.py --score` then reports completeness (our count ÷ true count) and precision by source, era and venue, weighted. **Status: sheet drawn, counts not yet entered.** The automatic cross-check in Section 6.5 gives the size of the source differences in the meantime.
""")

# ------------------------------------------------------------------ 5.2c recovery simulation
g = lambda f, t, a: s1[(s1.field == f) & (s1.truth == t) & (s1.analyst == a)].iloc[0]
grid = pd.DataFrame([{"truth \\ analyst's supply": {"field": "own field", "cs": "OpenAlex CS", "all": "OpenAlex all"}[t],
                      **{{"field": "own field", "cs": "OpenAlex CS", "all": "OpenAlex all"}[a]: f"{g('DB', t, a).bias:+.3f} / {g('ACL', t, a).bias:+.3f}" for a in ("field", "cs", "all")}} for t in ("field", "cs", "all")])
s3t = s3.assign(**{c: s3[c].map(f3) for c in s3.columns if c not in ("exp", "scenario")})[["scenario", "rise_ACL_true", "rise_ACL_est", "rise_DB_true", "rise_DB_est", "gap_bias_mean"]]
s3t.columns = ["analyst's supply", "NLP rise, truth", "NLP rise, estimated", "DB rise, truth", "DB rise, estimated", "bias of the NLP−DB gap (mean)"]
s4t = s4.assign(est_change_mean=s4.est_change_mean.map(lambda x: f"{x:.4f}"), true_change=s4.true_change.map(lambda x: f"{x:.4f}"))[["scenario", "true_change", "est_change_mean"]]
s4t.columns = ["simulated truth (NLP)", "true slope change", "estimated with CS supply"]
before("### 5.3 Q3 — Which old works are cited", f"""### 5.2c Recovery simulation: can the growth-normalised ageing rate be trusted?

**Why.** Section 6.1b removes literature growth with a supply model. That is only convincing if the estimator recovers a known truth even when the supply is wrong, because the true pool of citable work is not observable. `1st_run_of_improving/src/e5_recovery.py` generates references for each citing year 2005–2021 as P(age = a) ∝ S(year − a)·exp(−λ·a) with the real number of references per year, runs the Section 6.1b estimator, and repeats 300 times. Ages 0–15 are used for all supplies so that they are comparable.

**1. Right supply: unbiased.** With the true supply the bias is below 0.0001 and the standard deviation 0.001–0.002 for λ = 0.06 (the sampling noise is small because each year has thousands of references).

**2. Wrong supply: biased by as much as λ itself.** Bias of the estimate (databases / NLP), true λ = 0.06:

{mdtable(grid)}

An error in the supply that grows at rate δ per year moves λ by exactly −δ (simulated with δ = ±0.02, ±0.04: bias −0.0200 and −0.0400, standard deviation 0.002). The mean age under any supply is therefore **not a measurement of λ in absolute terms**; λ is reported as a comparison between fields and years under one supply, and the supply is varied (Section 6.1c).

**3. What is recovered under a wrong supply.** The true ageing rates are set to the own-field estimates of 6.1b and the analyst uses the wrong supply (rise of λ from 2013–16 to 2019–21):

{mdtable(s3t)}

The direction is recovered in every scenario (NLP rises by 0.08–0.13, databases by 0.01–0.04), but **a CS or all-works supply overstates the NLP rise by about 50%**, and the *difference* between the fields has a bias of about 0.02–0.04 whenever the fields are treated differently. The own-field supply is therefore the primary one, with CS and all works as sensitivity (Section 6.1c), and conclusions are limited to the sign and ordering.

**4. A wrong supply can fake a change of slope.** If λ is constant at 0.06 and the analyst uses the CS supply, the estimated post-2017 slope change of λ is {band:.4f} per year rather than 0. The table gives the same for a doubling of λ and for a small database-like rise:

{mdtable(s4t)}

Because the sampling noise is tiny, a standard significance test rejects in 100% of the runs even with no true change; **only the size of the slope change, compared with this spurious band, is informative**. The observed slope changes (Section 6.1c) are {sl('ACL', 'field').est:.3f} (NLP, own field) and {sl('DB', 'field').est:.3f} (databases): the NLP value is clearly above the band, the database value is inside it. In plain words: NLP's recent change is large enough to be real under every supply; a smaller change in databases cannot be told from supply error.

![Figure 18](../figures/run2_overview.png)

*Figure 18. (a) Bias of λ for each truth and each analyst supply (F own field, C CS, A all). (b) The rise of λ recovered under each supply. (c) Post-2017 slope change under the three supplies, with bootstrap intervals; grey = spurious band. (d) Same database papers under different reference sources (Section 6.5).*
""")

# ------------------------------------------------------------------ 5.8c author effects
a = afe.set_index("period")
et = ent.pivot(index="period", columns="entrant", values="maoc")
before("### 5.9 Subfields by title keyword", f"""### 5.8c Author fixed effects: new entrants or changed habits?

Is the rise of mAoC (and its post-2020 easing) a change in who publishes or in how the same authors cite? `1st_run_of_improving/src/e7_subfield_author_ml.py` stacks paper–author rows (weight 1 ÷ number of authors, venue effects, 2010s as reference period) and compares the period coefficients with and without author fixed effects (authors with at least two papers in the eight venues; DBLP's disambiguated names are the ids). Standard errors are clustered by venue and year.

| Period (reference 2010s) | Pooled coefficient | Within-author coefficient (SE) | Composition part (pooled − within) |
|---|---:|---:|---:|
""" + "\n".join(f"| {p} | {a.loc[p, 'pooled_multi_author_sample']:+.2f} | {a.loc[p, 'within_author']:+.2f} ({a.loc[p, 'se_within']:.2f}) | {a.loc[p, 'composition_part']:+.2f} |" for p in ("1990s", "2000s", "2020s")) + f"""

The within-author change is as large as the pooled change (2020s: {a.loc['2020s', 'within_author']:+.2f} against {a.loc['2020s', 'pooled_multi_author_sample']:+.2f}). **The same authors cite older work in the 2020s than in the 2010s; a change in the author mix does not produce the rise.** The composition part is about zero in the 1990s and 2000s and slightly negative in the 2020s (new authors pull the mean down by about 0.1 year). First-time authors (no earlier paper in the eight venues) cite {et.loc['2020s', True]:.2f} years back in the 2020s against {et.loc['2020s', False]:.2f} for returning authors (2010s: {et.loc['2010s', True]:.2f} against {et.loc['2010s', False]:.2f}), so the gap between newcomers and veterans has widened, but newcomers are a minority of author slots. **Limit:** "new" means new to these eight venues, and authors with one paper cannot enter the within estimator.
""")

# ------------------------------------------------------------------ 5.9b BH
tb = bh.sort_values("effect").assign(effect=lambda d: d.effect.map(lambda x: f"{x:+.2f}"), q=lambda d: d.q.map(lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"), change_after_2019=lambda d: d.change_after_2019.map(lambda x: f"{x:+.2f}"),
                                           q_change=lambda d: d.q_change.map(lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"))[["subfield", "papers", "effect", "q", "change_after_2019", "q_change"]]
tb.columns = ["Subfield", "Papers", "Adjusted effect on mAoC (years)", "q (BH)", "Change of the effect after 2019", "q (BH)  "]
before("## 6. Results: the new questions", f"""### 5.9b Subfields with control for multiple testing

The 15 title-keyword subfields of Section 5.9 are 15 tests. Effects are re-estimated with year and venue effects and **standard errors clustered by venue and year** (267 clusters), and Benjamini–Hochberg q-values are computed within each family of 15: (1) the adjusted effect of the subfield flag on mAoC, (2) the change of that effect after 2019 (flag × post-2019). A q below 0.05 means the finding survives the control of the false discovery rate.

{mdtable(tb)}

**{int(bh.sig_effect_BH05.sum())} of 15 effects survive** (all except Graphs/RDF and Spatial/temporal); {int((bh.p < .05).sum())} of 15 have p below 0.05 before the correction, so the correction removes none of the main findings. **{int(bh.sig_change_BH05.sum())} of 15 post-2019 changes survive**: the youth of machine-learning and LLM titles deepens, Indexing/storage and Spatial/temporal turn younger, and Query processing, Theory/logic and Streams turn older. Privacy/security (q = {bh.set_index('subfield').loc['Privacy/security', 'q_change']:.3f}) and Data mining (q = {bh.set_index('subfield').loc['Data mining', 'q_change']:.3f}) just miss the bar. The subfield flags are title keywords and overlap, so the 15 tests are not independent; BH is valid under positive dependence.
""")

# ------------------------------------------------------------------ 6.1c three supplies
W = pd.read_csv(R / "e6_three_supplies.csv")
cell = lambda r: f"{r.est:.3f} [{r.lo:.3f}, {r.hi:.3f}]" if not np.isnan(r.lo) else f"{r.est:.3f}"
rows = []
for what, lab in (("lam_2010", "λ in 2010"), ("lam_2015", "λ in 2015"), ("lam_2018", "λ in 2018"), ("lam_2021", "λ in 2021"), ("rise_2013_16_to_2019_21", "Rise of λ, 2013–16 → 2019–21"), ("slope_change_after_2017", "Slope change of λ after 2017 (per year)")):
    for fld, fl in (("ACL", "NLP"), ("DB", "databases"), ("ACL-DB", "NLP − databases")):
        d = W[(W.what == what) & (W.field == fld)]
        if len(d) == 3:
            rows.append({"Quantity": lab, "Field": fl, **{n: cell(d[d.supply == k].iloc[0]) for k, n in (("field", "Own field (primary)"), ("cs", "OpenAlex CS (sensitivity)"), ("all", "OpenAlex all works (sensitivity)"))}})
before("### 6.2 N3 — After 2022", f"""### 6.1c All three supplies in one table (own field primary)

The recovery simulation (Section 5.2c) shows that no supply is safe, so the three are reported side by side with the own-field supply (papers of the same field, DBLP main-track counts for databases and Anthology papers for NLP) as primary and the OpenAlex computer-science and all-works supplies as sensitivity. Ages 0–15, citing years 2005–2021, same estimator, 95% intervals from 500 bootstrap draws of papers within citing year (`1st_run_of_improving/src/e6_three_supplies.py`).

{mdtable(pd.DataFrame(rows))}

*Note on the age window: the 30-year cap of Section 1 does not apply here; this table uses ages 0–15 for all three supplies so that they share one window, whereas Section 6.1b used ages up to 30 for the CS and all-works supplies. The cap of 100 years in the headline means does not enter the ageing rates.*

**Reading.** (1) Under all three supplies NLP's λ rises sharply after 2015 (own field 0.024 → 0.102 from 2015 to 2021) while databases rise slowly (0.042 → 0.062). (2) The post-2017 slope change is positive in both fields under every supply, and larger in NLP; the NLP − databases difference is {ci(sl('ACL-DB','field').est, sl('ACL-DB','field').lo, sl('ACL-DB','field').hi)} with the own-field supply and 0.015–0.016 with the other two, and its interval excludes zero each time. (3) The CS and all-works supplies give larger numbers than the own-field supply for both fields, as the simulation predicts for a supply that grows faster than the true pool. (4) The simulation shows that a supply error alone can produce a slope change up to {band:.4f}; NLP's {sl('ACL','field').est:.3f}–{sl('ACL','all').est:.3f} is above that, databases' {sl('DB','field').est:.3f}–{sl('DB','all').est:.3f} is of the same order. **Conclusion: the faster ageing of NLP's citations after 2015 is robust to the supply; a database change of the same kind cannot be separated from supply error.** The intervals only reflect sampling of papers, not the choice of the supply, which is why three supplies are shown.
""")

# ------------------------------------------------------------------ 6.3b ML agreement
kk = lambda smp, a, b: e7k[(e7k['sample'] == smp) & (e7k.flag_a == a) & (e7k.flag_b == b)].iloc[0]
mlt = pd.DataFrame([
    {"Comparison": "Title keywords vs reference-venue flag", "κ (all years)": f"{kk('all', 'title_ml', 'ref_ml').kappa:.2f}", "κ (2015+)": f"{kk('2015+', 'title_ml', 'ref_ml').kappa:.2f}", "Raw agreement (2015+)": f"{kk('2015+', 'title_ml', 'ref_ml').agree:.1%}"},
    {"Comparison": "TF-IDF classifier (out of fold) vs reference-venue flag", "κ (all years)": f"{kk('all', 'clf_ml', 'ref_ml').kappa:.2f}", "κ (2015+)": f"{kk('2015+', 'clf_ml', 'ref_ml').kappa:.2f}", "Raw agreement (2015+)": f"{kk('2015+', 'clf_ml', 'ref_ml').agree:.1%}"},
    {"Comparison": "Title keywords vs TF-IDF classifier", "κ (all years)": f"{kk('all', 'title_ml', 'clf_ml').kappa:.2f}", "κ (2015+)": f"{kk('2015+', 'title_ml', 'clf_ml').kappa:.2f}", "Raw agreement (2015+)": f"{kk('2015+', 'title_ml', 'clf_ml').agree:.1%}"}])
efx = e7e.assign(share=e7e.share.map(lambda x: f"{x:.1%}"), effect_on_maoc=e7e.effect_on_maoc.map(lambda x: f"{x:+.2f}"), se=e7e.se.map(lambda x: f"{x:.2f}"))
efx["flag"] = efx.flag.map({"title_ml": "Title keywords (report's flag)", "ref_ml": "Reference-venue flag (≥ 20% of references with a known venue are AI/ML/NLP/CV, ≥ 3)", "clf_ml": "TF-IDF logistic classifier"})
efx.columns = ["Flag", "Share of 2015+ papers", "Effect on mAoC (years)", "SE (venue × year clusters)"]
auc = kk("all", "clf_p", "ref_ml").agree
before("### 6.4 N5 — Same-pipeline NLP rebuild (in progress)", f"""### 6.3b How good is the ML flag? Agreement between three definitions

The ML flag of Section 6.3 is a title-keyword rule. No hand labels exist yet, so two independent definitions are compared with it (`1st_run_of_improving/src/e7_subfield_author_ml.py`): a **reference-venue flag** (at least 20% of a paper's references with a known venue are in AI, ML, NLP or vision venues, and at least 3 such references; computed from the cited venues, not from the title), and a **TF-IDF logistic classifier** on titles, trained on the reference-venue flag and predicted out of fold (5 folds; area under the ROC curve {auc:.2f}).

{mdtable(mlt)}

Agreement is only fair to moderate (κ 0.23–0.41), lowest before 2015, when almost no paper is ML and the flags rarely fire (κ about 0.1 with 98% raw agreement). The classifier is closer to the reference-based flag than the keyword list is (κ 0.38 against 0.23 in 2015+), so some ML papers have no keyword in the title. **The substantive result does not depend on the flag.** Adjusted for year and venue, 2015+ papers flagged ML cite younger work:

{mdtable(efx)}

All three are between −1.9 and −2.1 years. A hand-labelled check is prepared (`1st_run_of_improving/data/ml_label_sheet.csv`: 100 papers flagged and 100 not flagged by the keywords, 2010+, with an empty column `is_ml_by_hand`); it will give true precision and recall of each flag once filled.
""")

# ------------------------------------------------------------------ 6.5 sources (DB)
pe = e8.copy()
lab = {"crossref - oa": "Crossref − OpenAlex", "grobid - oa": "GROBID − OpenAlex", "grobid - crossref": "GROBID − Crossref", "union_lo - oa": "Union, lower bound − OpenAlex", "union_hi - oa": "Union, upper bound − OpenAlex"}
mlab = {"maoc": "mean age per paper (years)", "old": "share of references aged ≥ 10", "log n_refs ratio": "log ratio of list lengths"}
pe = pe[pe.pair.isin(lab)]
pt = pd.DataFrame({"Pair": pe.pair.map(lab), "Quantity": pe.metric.map(mlab), "Papers": pe.papers, "Mean difference [95% CI]": [ci(e, lo, hi) for e, lo, hi in zip(pe.est, pe.lo, pe.hi)]})
eb = pd.read_csv(R / "e8_sources_by_era.csv")
et_ = pd.DataFrame({"Era": eb.era, "Pair": eb.pair.map(lab), "Papers": eb.papers, "Difference in mean age [95% CI]": [ci(e, lo, hi) for e, lo, hi in zip(eb.est, eb.lo, eb.hi)]})
before("## 7. Robustness and what could change the conclusions", f"""### 6.5 Database papers with more than one reference list: source differences and union bounds

**What is compared.** The database analysis uses one list per paper (OpenAlex; repaired with GROBID or Crossref when OpenAlex has fewer than 0.8 times their references). The raw tables, however, contain several lists for many papers. `1st_run_of_improving/src/e8_db_sources.py` takes every paper with at least two usable lists (at least 5 references with a year, ages 0–30) and compares the lists. The **union** is bounded without fuzzy matching of references: the lower bound takes, for each age, the larger count of the sources (the sources overlap as much as possible), the upper bound the sum (no overlap). Intervals are bootstrap intervals over venue-year clusters (1,000 draws).

{mdtable(pt)}

{mdtable(et_)}

**Reading.** (1) Other sources give *younger* reference lists than OpenAlex for the same papers: Crossref by {abs(cs_.est):.2f} years, GROBID by {abs(gr_.est):.2f} (GROBID lists are also about 44% longer: log ratio {e8[(e8.pair == 'grobid - oa') & (e8.metric == 'log n_refs ratio')].est.iloc[0]:.2f}, they keep web pages, preprints and software that OpenAlex does not resolve), and the union by {abs(ul.est):.2f}–{abs(uh.est):.2f}. (2) The share of old references is 0.6–2.7 points lower in the other lists. (3) The differences are larger in the 2010s and 2020s (GROBID − OpenAlex: −0.32 and −0.57) than in the 1990s–2000s (Crossref − OpenAlex: −0.12 and −0.06). **OpenAlex-based database ages are therefore somewhat too old, and more so recently**; a fuller list would bring the database series down by roughly 0.1–0.5 years in the 2020s, which would deepen the post-2020 easing. The size is small against the level (about 9 years) and against the NLP fall (about 3 years), but the direction matters for the claim "no sustained amnesia in databases". The repaired 2023–25 lists already use GROBID or Crossref for most papers, which limits the problem exactly where it would be largest. The hand-checked validation sample (Section 3.4b) will give the true list lengths.

**Symmetric pipelines for NLP.** The same rebuild for NLP (Section 6.4) uses GROBID and live Semantic Scholar; the OpenAlex variant, the repair-rule variant and the union need the OpenAlex cited years, which wait for the free daily budget (reset at 00:00 UTC). `python 1st_run_of_improving/src/nlp_analyze.py` produces the four variants once the tables exist.
""")

# ------------------------------------------------------------------ 6.4 interim update (S2 now complete)
cov = pd.read_csv(R / "nlp_interim_coverage.csv"); yl = pd.read_csv(R / "nlp_interim_yearly.csv"); yl = yl[yl.cap == 100]
vars_ = ["GROBID (open PDFs)", "Semantic Scholar, live 2026", "Singh et al. S2 (2022 pull)"]
db_ = pd.read_csv("results/q2_db_yearly.csv").set_index("year")
rows = []
for y in (2000, 2005, 2010, 2014, 2016, 2018, 2020, 2021, 2022, 2023, 2024, 2025):
    r = {"Year": y}
    for v in vars_:
        d = yl[(yl.variant == v) & (yl.year == y)]
        n = int(cov[cov.year == y][[c for c in cov.columns if c.startswith(v.split(" (")[0].split(",")[0]) and "usable" in c][0]].iloc[0])
        r[v.replace("Semantic Scholar, live 2026", "Semantic Scholar, live").replace(" (open PDFs)", "").replace("Singh et al. S2 (2022 pull)", "Singh et al. 2022 lists")] = f"{d.maoc.iloc[0]:.2f}" if len(d) and n >= 30 else "–"
    r["Databases (full set)"] = f"{db_.loc[y, "maoc"]:.2f}" if y in db_.index else ""
    rows.append(r)
new_tab = mdtable(pd.DataFrame(rows))
m = re.search(r"\| Year \| GROBID \| Semantic Scholar, live \| Singh et al\. 2022 lists \| Databases \(full set\) \|\n.*?\n\n(?=!\[Figure 17\])", s, re.S); assert m
s = s.replace(m.group(0), new_tab + "\n\n", 1)
sub("| Semantic Scholar, live 2026, by Anthology id | 54 of 77 batches (rate-limited) | 3,605 of 4,933 found |", "| Semantic Scholar, live 2026, by Anthology id | **finished**: 77 of 77 batches; 7,044 of 7,678 papers found | 5,104 with a list |")
sub("A dash means fewer than 30 usable papers (Semantic Scholar has almost no lists for ACL papers of 2010 and none yet for 2025).", "A dash means fewer than 30 usable papers (Semantic Scholar has almost no lists for ACL papers of 2010–2012 and 2007, and none for 2025; Singh et al.'s data end in 2021).")
sub("on 3,389 papers present in both, GROBID minus Semantic Scholar is +0.006 ± 0.033 years (correlation 0.95)", "on 4,797 papers present in both, GROBID minus Semantic Scholar is −0.013 ± 0.029 years (correlation 0.95)")

# ------------------------------------------------------------------ summary / robustness / limitations / next steps / file map
sub("**Reliability.**", f"""10. **The faster ageing of NLP citations after 2015 survives a wrong supply; a database change of the same kind would not.** A simulation with known truth (Section 5.2c) shows that a wrong supply can bias the ageing rate by as much as its own size and fake a slope change of up to {band:.4f} per year. NLP's post-2017 slope change is {sl('ACL','field').est:.3f}–{sl('ACL','all').est:.3f} under all three supplies, databases' {sl('DB','field').est:.3f}–{sl('DB','all').est:.3f} (Section 6.1c).
11. **OpenAlex-based database ages are slightly too old.** For papers with two lists, other sources are 0.2–0.5 years younger and the union 0.13–0.16 (Section 6.5). The author fixed-effect model shows that the rise of mAoC is a change in the habits of the same authors (Section 5.8c).

**Reliability.**""")
sub("| Different pipelines for the two fields |", f"| Wrong supply in the growth model | Recovery simulation (Section 5.2c): bias up to 0.03, spurious slope change up to {band:.4f}; three supplies in Section 6.1c | NLP robust, databases not separable |\n| Union of sources instead of one list | Bounds in Section 6.5: union {abs(ul.est):.2f}–{abs(uh.est):.2f} years younger than OpenAlex | Small, direction known |\n| Multiple subfield tests | BH q-values (Section 5.9b) | Main findings survive |\n| Different pipelines for the two fields |")
lim = re.search(r"13\. \*\*[^\n]*", s)
assert lim
s = s.replace(lim.group(0), lim.group(0) + f"""
14. **The supply is not observed.** Section 5.2c shows that λ is identified only relative to the supply; our conclusions are about the sign and ordering of changes, not the level of λ.
15. **Union bounds use year histograms, not matched references** (Section 6.5): the true union lies between the bounds, and the 5 references checked in the validation sample are still to be counted.
16. **The ML flag has no hand labels yet** (Section 6.3b); the agreement statistics compare three imperfect definitions.""", 1)
m = re.search(r"## 9\. Next steps.*?(?=## Appendix A)", s, re.S); assert m
NEXT = """## 9. Next steps

**Essential**

1. **Finish the symmetric pipeline.** NLP through OpenAlex, OpenAlex plus the repair rule and the union (waiting for the OpenAlex budget reset, `nlp_oa_daily.sh`, then `nlp_oa.py --parse` and `nlp_analyze.py`); databases through GROBID wherever PDFs are open (Section 6.5 covers 2,586 papers; the EDBT PDFs, `python src/grobid_datacite.py --workers 1`, add more). Report all differences with intervals.
2. **Hand-count the 192-paper validation sample** (Section 3.4b), then `validation_sample.py --score`.
3. **Complete the recovery simulation with a misspecified decay shape** (λ changing within the window) and a supply that is a mixture of own field and the wider literature.
4. **Hand-label the 200 ML titles** (Section 6.3b) and report precision, recall and κ against hand labels.

**Recommended**

5. Data statement for GROBID-derived tables (release derived reference tuples and identifiers only; check the terms of the hosts).
6. Add roman-numeral and "vol" tokens to the fuzzy rule so that volume I and II of a book are never merged; consider a DOI lookup through Crossref for the 12% of old references without title.
7. Check the data section of Singh et al.'s paper against their released files, and **verify the author list in the reference below** (it is probably wrong).
8. Write the paper for ISSI 2027 (deadline 15 January 2027) or *Quantitative Science Studies* / *Scientometrics*; Sections 1–7 map to Introduction, Data, Methods and Results, Appendices A and B to a supplement.

---

"""
s = s.replace(m.group(0), NEXT, 1)
sub("| Improvement run (this version) |", "| Improvement run 2 (this version) | `1st_run_of_improving/`: `src/e5_recovery.py`, `e6_three_supplies.py`, `e7_subfield_author_ml.py`, `e8_db_sources.py`, `validation_sample.py`, `fig_run2.py`, `build_report_30.py`; data `data/validation_sample.csv`, `data/ml_label_sheet.csv`, `data/db_multisource.parquet` |\n| Improvement run 1 |")

sub("(0.12–0.14 years, correlation 0.92–0.96)", "(0.11–0.14 years, correlation 0.92–0.96)")
sub("the Semantic Scholar run is 70% complete.", "Semantic Scholar has no lists for ACL papers of 2007 and 2010–2012 and none for 2025, so those years rest on GROBID alone.")
sub("the Semantic Scholar run is 70% complete; the OpenAlex variant","Semantic Scholar is complete (no lists for 2007, 2010–2012, 2025); the OpenAlex variant")
sub("GROBID on open PDFs is finished and Semantic Scholar is 70% finished.", "GROBID on open PDFs and Semantic Scholar are finished.")
OUT.mkdir(exist_ok=True)
(OUT / "Report_30.10.md").write_text(s)
CSS = "body{font:15px/1.55 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 16px;color:#222}table{border-collapse:collapse;margin:1rem 0;font-size:13px}td,th{border:1px solid #ccc;padding:4px 8px}th{background:#f2f2f2}img{max-width:100%}code{background:#f4f4f4;padding:0 3px}h1{font-size:1.6rem}blockquote{border-left:3px solid #bbb;margin:1rem 0;padding:.2rem 1rem;color:#444;background:#fafafa}"
body = markdown.markdown(s, extensions=["tables", "toc", "fenced_code"])


def emb(m):
    p = (OUT / m.group(1)).resolve()
    return 'src="data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode() + '"' if p.exists() else m.group(0)


body = re.sub(r'src="(\.\./[^"]+\.png)"', emb, body)
(OUT / "Report_30.10.html").write_text(f'<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Citational Amnesia in Database Research (Report for 30.10)</title><style>{CSS}</style>{body}')
print("md", len(s), "html", len(body))
