# Builds results/e68_label_interface.html: offline single-file hand-labelling tool for the 300-work sample (no group, venue or model label is shown). Progress is saved in the browser (localStorage); Export gives a CSV.
import pandas as pd, json
R = '2nd_run_of_improving/results/'
S = pd.read_csv(R + 'e68_topic_sample300.csv')[['row', 'title', 'year']]
A = pd.read_json('2nd_run_of_improving/data/e70b_abstracts_sample300.jsonl', lines=True)[['row', 'abstract']]
S = S.merge(A, on='row', how='left'); S['abstract'] = S.abstract.where(S.abstract.notna(), None); S['year'] = S.year.fillna(0).astype(int)
data = json.dumps(S.to_dict('records'), ensure_ascii=False).replace('</', '<\\/')
html = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Topic labelling sheet</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;margin:0;background:#f6f5f2;color:#1d1d1b}
header{background:#1d1d1b;color:#f6f5f2;padding:10px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
header input{padding:4px 8px;border-radius:4px;border:0;width:140px}
header button{padding:5px 10px;border-radius:4px;border:0;cursor:pointer}
#bar{height:6px;background:#ddd}#bar div{height:6px;background:#2f7d5b;width:0}
main{max-width:860px;margin:18px auto;padding:0 16px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:18px}
h2{margin:0 0 4px;font-size:21px}.meta{color:#666;font-size:14px;margin-bottom:10px}
.abs{background:#f1efe9;padding:10px 12px;border-radius:6px;font-size:14.5px;max-height:220px;overflow:auto}
.q{margin-top:16px;font-weight:600}.opts{display:flex;flex-wrap:wrap;gap:8px;margin-top:6px}
.opts button{padding:8px 12px;border:1px solid #bbb;background:#fff;border-radius:6px;cursor:pointer;font-size:15px}
.opts button.on{background:#2f7d5b;color:#fff;border-color:#2f7d5b}
.opts button small{color:inherit;opacity:.65;margin-right:5px}
textarea{width:100%;margin-top:6px;border:1px solid #bbb;border-radius:6px;padding:6px;font:inherit;box-sizing:border-box}
.nav{display:flex;gap:8px;margin-top:16px;flex-wrap:wrap}.nav button{padding:8px 14px;border:1px solid #888;background:#fff;border-radius:6px;cursor:pointer}
details{margin-top:14px;font-size:14px;color:#444}details p{margin:4px 0}
a{color:#2f5d8b}
</style></head><body>
<header><b>Topic labelling</b><label>Labeller <input id="who" placeholder="your initials"></label><span id="prog"></span><button id="exp">Export CSV</button><button id="imp">Import CSV</button><input type="file" id="file" accept=".csv" style="display:none"></header>
<div id="bar"><div></div></div>
<main><div class="card" id="card"></div>
<details><summary>Label definitions and keys</summary>
<p><b>DB-Theory</b>: formal work on data management (query languages, expressiveness, complexity, dependencies, logic, provenance semantics, bounds on joins).</p>
<p><b>DB-Systems</b>: building, implementing, tuning or measuring data systems (storage, indexing, query processing, transactions, integration, benchmarks, warehouses, tools).</p>
<p><b>ML</b>: machine and statistical learning, unless the centre is a database problem. <b>Algorithms</b>: algorithms, data structures, complexity, combinatorics, cryptography not framed as a database problem. <b>Other</b>: everything else. <b>Unclear</b>: title and abstract do not allow a judgement.</p>
<p><b>Database-related</b>: yes if the work addresses a data-management problem (storing, querying, integrating, cleaning, indexing, reasoning about data), whatever the label above. Judge what the work is about, not where it appeared.</p>
<p>Keys: 1-6 topic (Theory, Systems, ML, Algorithms, Other, Unclear); Y / N / U database-related; ← → previous / next; N and U are for the database-related question only.</p></details></main>
<script>
const DATA=__DATA__;
const TOP=['DB-Theory','DB-Systems','ML','Algorithms','Other','Unclear'];
let L={},i=0,KEY='e68_labels_v1';
try{L=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
try{document.getElementById('who').value=localStorage.getItem(KEY+'_who')||''}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(L));localStorage.setItem(KEY+'_who',document.getElementById('who').value)}catch(e){}}
function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function render(){
 const d=DATA[i],l=L[d.row]||{};
 const n=Object.values(L).filter(x=>x.topic&&x.db).length;
 document.getElementById('prog').textContent=`Work ${i+1} / ${DATA.length}  ·  labelled ${n}`;
 document.querySelector('#bar div').style.width=(100*n/DATA.length)+'%';
 document.getElementById('card').innerHTML=`<h2>${esc(d.title)}</h2><div class="meta">Year ${d.year||'unknown'} · <a target="_blank" rel="noopener" href="https://scholar.google.com/scholar?q=${encodeURIComponent(d.title)}">search the title</a></div>
 ${d.abstract?`<div class="abs">${esc(d.abstract)}</div>`:'<div class="meta">(no abstract available)</div>'}
 <div class="q">What is the work about?</div><div class="opts">${TOP.map((t,k)=>`<button class="${l.topic===t?'on':''}" data-t="${t}"><small>${k+1}</small>${t}</button>`).join('')}</div>
 <div class="q">Does it address a data-management problem?</div><div class="opts">${[['yes','Y'],['no','N'],['unsure','U']].map(([v,k])=>`<button class="${l.db===v?'on':''}" data-d="${v}"><small>${k}</small>${v}</button>`).join('')}</div>
 <div class="q">Note (optional)</div><textarea rows="2" id="note">${esc(l.note||'')}</textarea>
 <div class="nav"><button id="prev">← Previous</button><button id="next">Next →</button><button id="nextun">Next unlabelled</button></div>`;
 document.querySelectorAll('[data-t]').forEach(b=>b.onclick=()=>set('topic',b.dataset.t));
 document.querySelectorAll('[data-d]').forEach(b=>b.onclick=()=>set('db',b.dataset.d));
 document.getElementById('note').oninput=e=>{const r=DATA[i].row;L[r]=Object.assign(L[r]||{},{note:e.target.value});save()};
 document.getElementById('prev').onclick=()=>go(i-1);document.getElementById('next').onclick=()=>go(i+1);
 document.getElementById('nextun').onclick=()=>{for(let k=1;k<=DATA.length;k++){const j=(i+k)%DATA.length,x=L[DATA[j].row]||{};if(!(x.topic&&x.db)){go(j);return}}};
}
function set(k,v){const r=DATA[i].row;L[r]=Object.assign(L[r]||{},{[k]:v});save();render()}
function go(j){if(j>=0&&j<DATA.length){i=j;render();window.scrollTo(0,0)}}
document.addEventListener('keydown',e=>{if(e.target.tagName==='TEXTAREA'||e.target.tagName==='INPUT')return;
 if('123456'.includes(e.key)&&e.key)set('topic',TOP[+e.key-1]);
 else if(e.key==='y'||e.key==='Y')set('db','yes');else if(e.key==='n'||e.key==='N')set('db','no');else if(e.key==='u'||e.key==='U')set('db','unsure');
 else if(e.key==='ArrowRight')go(i+1);else if(e.key==='ArrowLeft')go(i-1)});
document.getElementById('who').oninput=save;
function q(s){return '"'+String(s==null?'':s).replace(/"/g,'""')+'"'}
document.getElementById('exp').onclick=()=>{const who=document.getElementById('who').value||'labeller';
 let out='row,title,year,topic_hand,db_related_hand,note,labeller\\n';
 DATA.forEach(d=>{const l=L[d.row]||{};out+=[d.row,q(d.title),d.year,q(l.topic||''),q(l.db||''),q(l.note||''),q(who)].join(',')+'\\n'});
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([out],{type:'text/csv'}));a.download='e68_labels_'+who+'.csv';a.click()};
document.getElementById('imp').onclick=()=>document.getElementById('file').click();
document.getElementById('file').onchange=e=>{const f=e.target.files[0];if(!f)return;const r=new FileReader();r.onload=()=>{
 const rows=[];let cur=[],cell='',inq=false,t=r.result;for(let k=0;k<t.length;k++){const c=t[k];if(inq){if(c=='"'){if(t[k+1]=='"'){cell+='"';k++}else inq=false}else cell+=c}else if(c=='"')inq=true;else if(c==','){cur.push(cell);cell=''}else if(c=='\\n'){cur.push(cell);rows.push(cur);cur=[];cell=''}else if(c!='\\r')cell+=c}
 rows.slice(1).forEach(x=>{if(x[0]&&(x[3]||x[4]))L[+x[0]]={topic:x[3],db:x[4],note:x[5]}});save();render()};r.readAsText(f)};
render();
</script></body></html>'''
open(R + 'e68_label_interface.html', 'w').write(html.replace('__DATA__', data)); print(len(S), S.abstract.notna().sum(), 'abstracts embedded')
