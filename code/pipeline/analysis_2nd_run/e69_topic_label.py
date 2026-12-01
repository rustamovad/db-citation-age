# Topic labeller run against the local llama.cpp server (OpenAI-compatible, port 8002, model alias gemma-4). Temperature 0, JSON output, resumable.
# Usage: python e69_topic_label.py INPUT.csv OUTPUT.jsonl [N] ; INPUT needs columns title, year and optionally abstract. Prompt text = prompts/topic_labeller_prompt.md (system + rules + few-shot).
import pandas as pd, requests, json, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
inp, out = sys.argv[1], Path(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else None
URL = 'http://127.0.0.1:8002/v1/chat/completions'
md = open('2nd_run_of_improving/prompts/topic_labeller_prompt.md').read()
sec = lambda a, b: md[md.index(a):md.index(b)]
SYSTEM = (sec('## System', '## Labels').replace('## System', '') + '\nLabels (field topic):' + sec('## Labels (field `topic`)', '## Output').split('\n', 1)[1] + sec('## Output', '## User message template').replace('## Output', 'Output:')).strip()
SHOTS = [(l[3:].split(' -> ')[0], l.split(' -> ')[1]) for l in sec('## Few-shot examples', '## Validation protocol').splitlines() if re.match(r'^\d\. ', l)]
msgs0 = [{'role': 'system', 'content': SYSTEM}]
for q, a in SHOTS: msgs0 += [{'role': 'user', 'content': q.replace(' | Abstract: (not available)', '').replace(' | ', '\n')}, {'role': 'assistant', 'content': a.strip()}]
D = pd.read_csv(inp); D = D.head(N) if N else D
done = set(json.loads(l)['row'] for l in out.read_text().splitlines()) if out.exists() else set()
def one(r):
    ab = r.get('abstract'); ab = ab if isinstance(ab, str) and ab.strip() else '(not available)'
    u = f"Title: {r['title']}\nAbstract: {ab[:1800]}\nYear: {'' if pd.isna(r.get('year')) else int(r['year'])}"
    for a in range(3):
        try:
            x = requests.post(URL, json={'model': 'gemma-4', 'messages': msgs0 + [{'role': 'user', 'content': u}], 'temperature': 0, 'max_tokens': 120}, timeout=120).json()['choices'][0]['message']['content']
            m = re.search(r'\{.*\}', x, re.S); j = json.loads(m.group(0)); j['row'] = int(r['row']); j['mode'] = 'title+abstract' if ab != '(not available)' else 'title'; return j
        except Exception as e: err = str(e)[:80]; time.sleep(2)
    return {'row': int(r['row']), 'error': err}
rows = [r for _, r in D.iterrows() if int(r['row']) not in done]; t = time.time()
with out.open('a') as f, ThreadPoolExecutor(4) as ex:
    for i, j in enumerate(ex.map(one, rows)):
        f.write(json.dumps(j) + '\n'); f.flush()
        if i % 50 == 0: print(i, f'{time.time()-t:.0f}s', flush=True)
print('done', len(rows), f'{time.time()-t:.0f}s')
