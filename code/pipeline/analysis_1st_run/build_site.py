"""Builds the project website (explainer + validation tool) -> scratchpad/site/index.html. The 192 sampled papers come from data/validation_sample.csv."""
import json, sys
import pandas as pd
OUT = sys.argv[1]
V = pd.read_csv("1st_run_of_improving/data/validation_sample.csv")
G = pd.read_csv("1st_run_of_improving/data/site_groups.csv").set_index("pid").g
V = V[V.pid.isin(G.index)]
V["g"] = V.pid.map(G)
V["id"] = V.pid.str.replace("/", "_")
papers = [dict(id=r.id, v=r.venue, y=int(r.year), era=r.era, src=r.source, t=r.title, link=r.link if isinstance(r.link, str) else "", n=int(r.our_n_refs),
               refs=[x.strip() for x in str(r.check_refs).split("; [") if x.strip()], w=round(float(r.weight), 2), g=r.g) for r in V.itertuples()]
for p in papers:  # restore the '[' removed by the split
    p["refs"] = [x if x.startswith("[") else "[" + x for x in p["refs"]]
HTML = open("1st_run_of_improving/src/site_template.html").read().replace("/*PAPERS*/[]", json.dumps(papers, ensure_ascii=False))
open(OUT, "w").write(HTML); print(len(papers), "papers", len(HTML))
