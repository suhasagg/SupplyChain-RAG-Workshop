"""Module 1: reproducible hands-on workshop. Run --live to use configured APIs."""
import argparse,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from workshop import Search,answer,metrics,load_records,load_queries
from experiments import run,run_1

# Exercises 1–7: query change, k, threshold, paraphrases, semantic approximation,
# category filter, and batch vs one-at-a-time transformation.
def search_with_threshold(query_text, threshold=0.15, k=5):
    return Search().rank(query_text,k,threshold=threshold)
def search_with_category(query,category_filter=None,top_k=5):
    return Search().rank(query,top_k,filters={'category':category_filter} if category_filter else None)
def compare_paraphrases(queries):
    s=Search();matrix=s.vectorizer.transform(queries);return (matrix@matrix.T).toarray().tolist()
def solve():
    s=Search();q='Missed vessel sailing cutoff';result={
       '1_query':s.rank(q,3),'2_k':{k:s.rank(q,k) for k in (1,3,5)},
       '3_threshold':search_with_threshold(q),'4_compare':compare_paraphrases([q,'Container rolled after port gate closure']),
       '5_semantic':s.rank(q,3,'latent'),'6_filter':search_with_category('delayed shipment','Transport'),
       '7_batch_and_bonus_heatmap':run_1()}
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--live',action='store_true');args=parser.parse_args()
    if args.live:run(1,True)
    else:
        result=solve();from workshop import save;save('01_solutions.json',result);print('Module 1: completed solution results in analysis/')
