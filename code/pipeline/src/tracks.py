"""Track of every DBLP paper: main conference/journal track vs workshop vs companion (demos, industry, student, PhD workshops).
DBLP files workshop and companion papers under the same key prefixes (conf/icde/, conf/edbt/, conf/sigmod/ ...); the proceedings key in <crossref> tells them apart:
booktitle 'ICDE Workshops', 'SIGMOD Conference Companion', 'EDBT/ICDT Workshops', 'PhD@VLDB' ... Journals and PACMMOD/PVLDB are 'main'.
Writes data/clean/dblp_tracks.parquet (dblp_key, track). Usage: python src/tracks.py  (needs data/clean/dblp_crossref.parquet, built from the DBLP dump)"""
import re
import pandas as pd

c = pd.read_parquet("data/clean/dblp_crossref.parquet")
MAIN = {"ICDE", "SIGMOD Conference", "EDBT", "VLDB", "PODS", "ICDT", "CIDR"}   # <booktitle> of the main conference tracks


def track(key, cr, bt):
    """main = the conference's own proceedings; companion = SIGMOD/PODS Companion; everything else filed under the same prefix (ICDE Workshops, EDBT/ICDT Workshops,
    PhD@VLDB, HILDA@SIGMOD, DBTest, ...) = workshop (PhD symposia and demo sessions are counted here too)."""
    bt = bt or ""
    if bt in MAIN:
        return "main"
    return "companion" if "companion" in bt.lower() else "workshop"


c["track"] = [track(k, a, b) for k, a, b in zip(c.dblp_key, c.crossref, c.booktitle)]
d = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key")
t = d[["dblp_key", "venue", "year"]].merge(c[["dblp_key", "track"]], on="dblp_key", how="left")
t["track"] = t.track.fillna("main")   # journals / PACMMOD / PVLDB have no <crossref>
t[["dblp_key", "track"]].to_parquet("data/clean/dblp_tracks.parquet")
print(pd.crosstab(t.venue, t.track, margins=True))
print(t[t.track != "main"].groupby(["venue", "track"]).year.agg(["min", "max"]))
