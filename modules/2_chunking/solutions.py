"""Module 2: reproducible hands-on workshop. Run --live to use configured APIs."""
import argparse,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from workshop import Search,answer,metrics,load_records,load_queries
from experiments import run,run_2

# Exercises: chunk size, query, k, filters, comparison, scores, persistence,
# semantic split and MMR. Offline persistence is safe JSON rebuild.
def search_chunks(query,size=350,k=3,filters=None,mmr=False):
    return Search(size=size).rank(query,k,filters=filters,mmr=mmr)
def solve():
    import tempfile
    s=Search(size=350);q='missed dock appointment';result={
       '1_chunk_size':{z:len(Search(size=z).docs) for z in (180,350,550)},
       '2_query':search_chunks(q),'3_k':{z:search_chunks(q,k=z) for z in (1,3,5)},
       '4_filter':search_chunks(q,filters={'category':'Transport'}),
       '5_comparison':run_2()['comparison'],'6_scores':[(h['id'],h['score']) for h in search_chunks(q)],
       '7_combined':search_chunks(q,filters={'category':'Transport','priority':'High'}),
       'bonus':{m:len(Search(size=350,strategy=m).docs) for m in ('fixed','semantic')}}
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'records.json';s.persist(p);restored=Search(json.loads(p.read_text()),size=350)
        result['8_persistence']=[x['id'] for x in s.rank(q)]==[x['id'] for x in restored.rank(q)]
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--live',action='store_true');args=parser.parse_args()
    if args.live:run(2,True)
    else:
        result=solve();from workshop import save;save('02_solutions.json',result);print('Module 2: completed solution results in analysis/')
