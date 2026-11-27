"""Shared, deterministic logistics-record experiments. No network calls on import."""
from __future__ import annotations
import json, re, time, math, os, hashlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/synthetic_logistics_records.json'
EVAL=ROOT/'modules/5_evaluation/evaluation_queries.json'
OUT=ROOT/'analysis'
STOP={'the','a','an','and','or','of','to','on','in','is','are','do','we','how','what','should','for','with','after','be','by','about','can','it','why','our','during'}
ALIASES={'vendor':'supplier','vessel':'vessel sailing','reefer':'reefer refrigerated','stock':'stock inventory','delivery':'delivery receipt','tariff':'tariff classification','freight':'freight shipment','sku':'sku item','eta':'eta arrival','temperature':'temperature logger','picks':'picks pick','cartons':'cartons carton','truck':'truck vehicle','ot if':'otif'}
def load_records(): return json.loads(DATA.read_text())
def load_queries(): return json.loads(EVAL.read_text())
def norm(s):
 s=s.lower()
 for a,b in ALIASES.items(): s=re.sub(r'\b'+re.escape(a)+r'\b',b,s)
 return s
def tokens(s): return [x for x in re.findall(r'[a-z0-9]+',norm(s)) if x not in STOP]
def text(r): return '\n'.join(f'{k}: {r[k]}' for k in ('record_id','shipment_id','title','description','root_cause','resolution','verification','category','priority','hub','supplier'))
def save(name,obj):
 OUT.mkdir(exist_ok=True);(OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');return obj
def chunks(s,size=180,overlap=30,strategy='recursive'):
 if not 0<=overlap<size: raise ValueError('Require 0 <= overlap < size')
 if strategy=='structure': return [x for x in s.splitlines() if x.strip()]
 if strategy=='semantic':
  # Offline sentence-boundary approximation; live semantic splitter in integrations.
  units=re.split(r'(?<=[.!?])\s+|\n',s); out=[]; current=''
  for u in units:
   if current and len(current)+len(u)+1>size: out.append(current);current=''
   current=(current+' '+u).strip()
  if current: out.append(current)
  return out
 out=[];start=0
 while start<len(s):
  end=min(len(s),start+size)
  if strategy=='recursive' and end<len(s):
   cut=max(s.rfind('\n',start+size//2,end),s.rfind(' ',start+size//2,end))
   if cut>start+overlap: end=cut+1
  out.append(s[start:end]);
  if end==len(s): break
  start=end-overlap
 return out
class Search:
 def __init__(self,records=None,size=None,overlap=25,strategy='recursive'):
  self.records=load_records() if records is None else records; self.docs=[]
  for r in self.records:
   parts=[text(r)] if size is None else chunks(text(r),size,overlap,strategy)
   for i,part in enumerate(parts): self.docs.append({'id':r['record_id'],'chunk_id':f"{r['record_id']}:{i}",'text':part,'category':r['category'],'priority':r['priority'],'hub':r['hub']})
  self.vectorizer=TfidfVectorizer(tokenizer=tokens,token_pattern=None,lowercase=False,ngram_range=(1,2),sublinear_tf=True)
  self.matrix=self.vectorizer.fit_transform([d['text'] for d in self.docs]); self.svd=TruncatedSVD(n_components=min(12,self.matrix.shape[0]-1,self.matrix.shape[1]-1),random_state=42); self.latent=self.svd.fit_transform(self.matrix)
 def scores(self,q,method='vector'):
  v=self.vectorizer.transform([q]); lexical=(self.matrix@v.T).toarray().ravel()
  if method=='keyword':
   qt=set(tokens(q));return np.array([len(qt&set(tokens(d['text'])))/max(1,len(qt)) for d in self.docs])
  if method=='latent':
   a=self.svd.transform(v)[0];return self.latent@a/np.maximum(np.linalg.norm(self.latent,axis=1)*np.linalg.norm(a),1e-12)
  return lexical
 def rank(self,q,k=3,method='vector',filters=None,threshold=0,branch_factor=2,mmr=False):
  if k < 1 or branch_factor < 1: raise ValueError('k and branch_factor must be positive')
  if method not in ('vector','keyword','latent','hybrid','tree','summary'):raise ValueError('Unknown retrieval method')
  filt=filters or {}; candidates=[i for i,d in enumerate(self.docs) if all(d.get(key)==val for key,val in filt.items())]; s=self.scores(q,'vector' if method in ('hybrid','tree','summary') else method)
  if method=='hybrid':
   b=self.scores(q,'keyword'); a_order=sorted(candidates,key=lambda i:(-s[i],i)); b_order=sorted(candidates,key=lambda i:(-b[i],i)); ranks={i:1/(60+j+1) for j,i in enumerate(a_order) if s[i]>0};
   for j,i in enumerate(b_order):
    if b[i]>0:ranks[i]=ranks.get(i,0)+1/(60+j+1)
   s=np.array([ranks.get(i,0) for i in range(len(self.docs))])
  if method=='tree':
   cats=defaultdict(list)
   for i in candidates:cats[self.docs[i]['category']].append(i)
   ordered=sorted(cats,key=lambda c:(-max(s[i] for i in cats[c]),c))[:branch_factor];candidates=[i for c in ordered for i in cats[c]]
  if method=='summary': k=len(candidates); s=np.ones(len(self.docs))
  candidates=[i for i in candidates if s[i]>threshold];selected=[];seen=set()
  while candidates and len(selected)<k:
   def utility(i):
    redundancy=max((float((self.matrix[i]@self.matrix[j].T).toarray()[0,0]) for j in selected),default=0) if mmr else 0
    return (.7*s[i]-.3*redundancy if mmr else s[i],-i)
   i=max(candidates,key=utility);candidates.remove(i)
   if self.docs[i]['id'] in seen:continue
   seen.add(self.docs[i]['id']);selected.append(i)
  return [dict(self.docs[i],score=float(s[i])) for i in selected]
 def persist(self,path):
  # JSON only, rebuild vectorizer from validated inputs rather than loading pickle.
  Path(path).write_text(json.dumps(self.records))
def metrics(ids,relevant,k):
 ids=list(dict.fromkeys(ids))[:k]; rel=set(relevant); hits=len(set(ids)&rel); p=hits/k if k else 0;r=hits/len(rel) if rel else 0;rr=next((1/(i+1) for i,x in enumerate(ids) if x in rel),0)
 return {'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0,'mrr':rr,'hit':float(hits>0)}
def answer(q,search=None,k=3,method='vector',filters=None,threshold=None,mmr=False):
 search=search or Search();threshold = (0.0 if method=='hybrid' else .055) if threshold is None else threshold;hits=search.rank(q,k,method,filters,threshold,mmr=mmr); records={r['record_id']:r for r in search.records}
 if not hits:return {'answer':'Insufficient evidence in the logistics records. Consult the responsible operations owner.','sources':[],'retrieved':[],'abstained':True}
 # Extractive baseline, includes each retrieved record; not a generative LLM.
 lines=[f"{records[h['id']]['resolution']} [{h['id']}]" for h in hits]
 return {'answer':'\n'.join(lines),'sources':[h['id'] for h in hits],'retrieved':hits,'abstained':False}
def evaluate(search=None,k=3,method='vector',**kw):
 search=search or Search(); rows=[]
 for q in load_queries():
  t=time.perf_counter(); a=answer(q['question'],search,k,method,**kw);lat=(time.perf_counter()-t)*1000;m=metrics(a['sources'],q['relevant_record_ids'],k)
  facts=q['expected_facts']; coverage=sum(f in a['answer'].lower() for f in facts)/len(facts); records={r['record_id']:r for r in search.records};grounded=all(records[i]['resolution'] in a['answer'] for i in a['sources']) and bool(a['sources']); lines=a['answer'].splitlines(); citation_valid=all(any(f'[{i}]' in line and records[i]['resolution'] in line for i in a['sources']) for line in lines) if not a['abstained'] else True
  rows.append(dict(query_id=q['query_id'],question=q['question'],expected=q['relevant_record_ids'],retrieved=a['sources'],answer=a['answer'],reference=q['reference_answer'],scores=[round(x['score'],6) for x in a['retrieved']],**m,exact_fact_coverage=coverage,extractive_groundedness=float(grounded),citation_valid=float(citation_valid),latency_ms=lat,retrieved_chunk_words=sum(len(x['text'].split()) for x in a['retrieved']),estimated_context_words=sum(len(text(records[i]).split()) for i in a['sources'])))
 fields=['precision','recall','f1','mrr','hit','exact_fact_coverage','extractive_groundedness','citation_valid','latency_ms','estimated_context_words','retrieved_chunk_words'];return {'k':k,'method':method,'means':{f:sum(x[f] for x in rows)/len(rows) for f in fields},'rows':rows}
def release_gate(m):
 if m['recall']<.7 or m['citation_valid']<1 or m['extractive_groundedness']<.9:return 'BLOCK'
 if m['recall']<.9 or m['exact_fact_coverage']<.9:return 'REVIEW'
 return 'PASS (offline regression only)'
def cost_estimate(input_tokens,output_tokens,input_rate=.15,output_rate=.60):return (input_tokens*input_rate+output_tokens*output_rate)/1_000_000
