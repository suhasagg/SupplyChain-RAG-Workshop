"""Repeatable offline experiments used by every demo and solution.
Measurements are local, no paid model calls. Run from any working directory.
"""
from __future__ import annotations
import json,time,statistics,math,sys,tempfile
from collections import Counter
from pathlib import Path
import numpy as np
import workshop as w
from workshop import Search,answer,evaluate,metrics,load_records,load_queries,save,ROOT

def compact(e):return {'method':e['method'],'k':e['k'],**e['means']}
def run_1():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=Search();q=load_queries()[0]['question'];mat=(s.matrix@s.matrix.T).toarray();fig,ax=plt.subplots(figsize=(10,8));im=ax.imshow(mat,vmin=0,vmax=1,cmap='viridis');ids=[x['record_id'] for x in s.records];ax.set_xticks(range(len(ids)),ids,rotation=90);ax.set_yticks(range(len(ids)),ids);fig.colorbar(im,ax=ax,label='TF-IDF cosine');fig.tight_layout();fig.savefig(w.OUT/'embedding_similarity.png',dpi=150);plt.close(fig)
    examples=[]
    for z in [q,'A ship missed the gate deadline','Temperature logger went outside spec','What is the orbital period of Neptune?']:
        examples.append({'query':z,'sparse':s.rank(z,5),'latent':s.rank(z,5,'latent')})
    batch=[x['question'] for x in load_queries()];t=time.perf_counter();s.vectorizer.transform(batch);bt=time.perf_counter()-t;t=time.perf_counter();[s.vectorizer.transform([x]) for x in batch];st=time.perf_counter()-t
    return save('01_embeddings.json',{'records':len(s.records),'shape':list(s.matrix.shape),'latent_dimensions':int(s.latent.shape[1]),'examples':examples,'thresholds':{str(th):[x['id'] for x in s.rank(q,5,threshold=th)] for th in (.05,.15,.3,.5)},'category_filter':s.rank('shipment delay',3,filters={'category':'Transport'}),'batch_ms':bt*1000,'single_ms':st*1000,'metrics':[compact(evaluate(s,3,m)) for m in ('vector','latent','keyword')]})
def run_2():
    rows=[];detail={}
    for strategy in ('fixed','recursive','semantic','structure'):
        for size in (180,350,550):
            t=time.perf_counter();s=Search(size=size,overlap=30,strategy=strategy);elapsed=(time.perf_counter()-t)*1000;ev=evaluate(s);lengths=[len(d['text']) for d in s.docs];rows.append({'strategy':strategy,'size':size,'chunks':len(s.docs),'mean_chars':statistics.mean(lengths),'build_ms':elapsed,**ev['means']});detail[f'{strategy}:{size}']=ev['rows']
    s=Search(size=350);q='shipment delay';f=s.rank(q,4,filters={'category':'Transport','priority':'High'});mmr=s.rank(q,4,mmr=True)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'records.json';s.persist(p);reloaded=Search(json.loads(p.read_text()),size=350);same=[x['id'] for x in reloaded.rank(q)]==[x['id'] for x in s.rank(q)]
    return save('02_chunking.json',{'comparison':rows,'query_rows':detail,'filter':f,'mmr':mmr,'persistence_rank_matches':same,'semantic_note':'Sentence-boundary approximation; live SemanticChunker uses embeddings.'})
def run_3():
    s=Search();comp={};detail={}
    for method in ('vector','summary','tree','keyword','hybrid','latent'):
        e=evaluate(s,3,method) if method!='summary' else evaluate(s,len(s.records),method)
        comp[method]=compact(e);detail[method]=e['rows']
    q='temperature excursion and reefer power';branches={str(n):s.rank(q,5,'tree',branch_factor=n) for n in (1,2,3)}
    return save('03_indexing.json',{'comparison':comp,'query_rows':detail,'tree_branches':branches,'summary_note':'Exhaustive corpus baseline evaluated at k=20; not comparable to k=3 precision. Offline category tree is not a LlamaIndex generated summary tree.'})
def run_4():
    s=Search();q=load_queries()[10]['question'];examples={m:answer(q,s,3,m) for m in ('vector','hybrid','keyword')};examples['filtered']=answer('shipment delay',s,3,filters={'category':'Transport'});examples['abstention']=answer('neptune orbital diameter',s,3,threshold=.15);examples['mmr']=answer(q,s,3,mmr=True)
    # Extractive pipeline variants: each selected source contributes only its approved resolution.
    hit=examples['vector']['retrieved'];record={r['record_id']:r for r in load_records()};parts=[f"{record[h['id']]['resolution']} [{h['id']}]" for h in hit];modes={'stuff':'\n'.join(parts),'map_reduce':'\n'.join(dict.fromkeys(parts)),'refine':'\n'.join(parts),'map_rerank':parts[0] if parts else ''}
    return save('04_rag_pipeline.json',{'examples':examples,'response_modes':modes,'note':'Offline modes are extractive demonstrations, not LLM response-mode experiments.'})
def run_5():
    s=Search();comp=[];runs={}
    for method in ('vector','hybrid','keyword','latent'):
        for k in (1,3,5,7):
            e=evaluate(s,k,method);comp.append(compact(e));runs[f'{method}:{k}']=e
    base=runs['vector:3'];failures=[r for r in base['rows'] if r['recall']<1 or r['exact_fact_coverage']<1 or r['citation_valid']<1];negative=[{'question':q,**answer(q,s,threshold=.15)} for q in ['What is the orbital radius of Neptune?','How to tune a violin?','What is the current fuel surcharge for carrier X?','Give a legal ruling on international tariffs.']]
    return save('05_evaluation.json',{'baseline':base,'comparison':comp,'all_runs':runs,'failure_cases':failures,'negative_cases':negative,'release_gate':w.release_gate(base['means']),'generation_note':'Exact source-span and fact coverage only; semantic LLM judge not run offline.','estimated_cost':{'assumed_input_tokens':1000,'assumed_output_tokens':150,'input_usd_per_million':.15,'output_usd_per_million':.60,'usd':w.cost_estimate(1000,150)}})
def run_6():
    sys.path.insert(0,str(ROOT/'modules/6_agentic_rag'));from tools import OfflineAgent
    a=OfflineAgent();cases=[('How to resolve damaged cartons?',['search_records']),('Find SHP-1002',['lookup_shipment']),('What about that shipment?',['lookup_shipment']),('List critical Cold Chain records',['filter_records']),('How many records are in each category?',['statistics']),('Find SHP-1002 and explain the issue',['lookup_shipment','search_records']),('Find LOG-999',['lookup_record'])];out=[]
    for q,expected in cases:
        t=time.perf_counter();r=a.run(q);out.append({'query':q,'expected_tools':expected,'actual_tools':r['tools'],'passed':r['tools']==expected,'latency_ms':(time.perf_counter()-t)*1000,'result':r})
    cross=a.run('What about that shipment?',session_id='other');return save('06_agentic_rag.json',{'cases':out,'tool_accuracy':sum(x['passed'] for x in out)/len(out),'cross_session_tools':cross['tools'],'budget_check':OfflineAgent(0).run('How many records?')})
RUNNERS=[run_1,run_2,run_3,run_4,run_5,run_6]
def run(module,live=False,solutions=False):
    if live:
        import live as provider
        report=provider.demo(module);print(json.dumps(report,indent=2,default=str));return report
    report=RUNNERS[module-1]();print(f'Module {module}: offline experiment saved in analysis/');
    if module==5:print(json.dumps(report['baseline']['means'],indent=2));print(report['release_gate'])
    elif module==6:print('Tool-selection accuracy:',report['tool_accuracy'])
    else:print('Sections:',', '.join(report))
    return report
if __name__=='__main__':
    for i in range(1,7):run(i)
