"""Module 4: reproducible hands-on workshop. Run --live to use configured APIs."""
import argparse,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from workshop import Search,answer,metrics,load_records,load_queries
from experiments import run,run_4

# Exercises: grounded prompt, retrieval tuning, citations, fallback, response modes,
# metadata, streaming, conversation, hallucination verification.
def format_docs(docs):
    return '\n\n'.join(f"[{d['id']}] {d['text']}" for d in docs)
def smart_rag(query,search=None,min_score_threshold=.15):
    return answer(query,search,threshold=min_score_threshold)
def detect_hallucination(answer_text,source_records):
    # Exact-span verifier, not a semantic judge; use live.judge for semantic review.
    allowed={f"{r['resolution']} [{r['record_id']}]" for r in source_records}
    return [line for line in answer_text.splitlines() if line not in allowed]
def solve():
    s=Search();q='Temperature excursion and reefer power interruption';a=answer(q,s);sources=[r for r in load_records() if r['record_id'] in a['sources']]
    return {'1_grounded_prompt': 'Use only evidence; cite LOG IDs; abstain when evidence is insufficient.',
    '2_tune':{k:answer(q,s,k) for k in (1,3,5)},'3_citations':format_docs(a['retrieved']),
    '4_fallback':smart_rag('Neptune orbital radius',s),'5_modes':run_4()['response_modes'],
    '6_filter':answer(q,s,filters={'category':'Cold Chain'}),'7_stream_example':list(a['answer'].split()),
    '8_history_example':answer(q+' what controls should we use',s),
    'bonus_bad_claims':detect_hallucination(a['answer']+'\nThe lot is authorized for release.',sources)}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--live',action='store_true');args=parser.parse_args()
    if args.live:run(4,True)
    else:
        result=solve();from workshop import save;save('04_solutions.json',result);print('Module 4: completed solution results in analysis/')
