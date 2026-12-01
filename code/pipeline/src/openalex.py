"""Small OpenAlex client with retry/backoff. No key needed for pilot-size use; add api_key param for the full pull."""
import os, re, time
from pathlib import Path
import requests

BASE = "https://api.openalex.org"
SESSION = requests.Session()
_KEY = Path(".oakey")
API_KEY = _KEY.read_text().strip() if _KEY.exists() else os.environ.get("OPENALEX_API_KEY")


class BudgetExhausted(RuntimeError):
    pass


def _get(path, params=None, retries=8):
    params = dict(params or {})
    if API_KEY:
        params["api_key"] = API_KEY
    for a in range(retries):  # waits 1,2,4,...32s
        r = SESSION.get(BASE + path, params=params, timeout=60)
        if r.status_code == 429 and "budget" in r.text.lower():
            raise BudgetExhausted(r.json().get("message", "")[:200])  # not transient: stop, do not retry
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** a)
            continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"OpenAlex failed: {path}")


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""


def work_by_doi(doi, select="id,title,publication_year,cited_by_count,referenced_works"):
    return _get(f"/works/doi:{doi}", {"select": select})


def work_by_title(title, year, select="id,title,publication_year,cited_by_count,referenced_works"):
    """Accept a hit only if normalised titles are equal and the year is within 1."""
    j = _get("/works", {"filter": f"title.search:{re.sub(r'[^A-Za-z0-9 ]+', ' ', title)[:200]},publication_year:{year-1}|{year}|{year+1}",
                       "per-page": 5, "select": select})
    for w in (j or {}).get("results", []):
        if norm_title(w.get("title")) == norm_title(title):
            return w
    return None


def works_by_ids(ids, select="id,title,publication_year,primary_location"):
    """ids: OpenAlex URLs or W-ids. Batches of 100."""
    short = [i.rsplit("/", 1)[-1] for i in ids]
    out = {}
    for i in range(0, len(short), 100):
        j = _get("/works", {"filter": "openalex_id:" + "|".join(short[i:i + 100]), "per-page": 100, "select": select})
        for w in (j or {}).get("results", []):
            out[w["id"]] = w
    return out
