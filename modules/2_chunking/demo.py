"""Module 2: reproducible hands-on workshop. Run --live to use configured APIs."""
import argparse,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from workshop import Search,answer,metrics,load_records,load_queries
from experiments import run,run_2

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--live',action='store_true');args=parser.parse_args();run(2,args.live)
