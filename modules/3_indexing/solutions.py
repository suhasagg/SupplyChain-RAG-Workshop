"""Module 3: reproducible hands-on workshop. Run --live to use configured APIs."""
import argparse,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from workshop import Search,answer,metrics,load_records,load_queries
from experiments import run,run_3

# Exercises: branch factor, keywords, index comparison, persistence, metadata,
# build timing, hybrid fusion. Offline index models are explicitly approximations.
def query_with_branch_info(search,query,branch_factor):
    hits=search.rank(query,5,'tree',branch_factor=branch_factor)
    return {'branch_factor':branch_factor,'categories':list(dict.fromkeys(h['category'] for h in hits)),'hits':hits}
def solve():
    import tempfile,time
    q='reefer power interruption';s=Search();out={'1_query':s.rank(q),'2_k':{k:s.rank(q,k) for k in (1,3,5)},
    '3_branch':[query_with_branch_info(s,q,k) for k in (1,2,3)],'4_keyword':s.rank('SHP-1002 temperature logger',3,'keyword'),
    '5_compare':run_3()['comparison'],'7_metadata':s.rank(q,3,filters={'category':'Cold Chain'}),'bonus_hybrid':s.rank(q,3,'hybrid')}
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'records.json';s.persist(p);out['6_reload']=Search(json.loads(p.read_text())).rank(q)==s.rank(q)
    t=time.perf_counter();Search();out['8_offline_build_ms']=(time.perf_counter()-t)*1000
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--live',action='store_true');args=parser.parse_args()
    if args.live:run(3,True)
    else:
        result=solve();from workshop import save;save('03_solutions.json',result);print('Module 3: completed solution results in analysis/')
