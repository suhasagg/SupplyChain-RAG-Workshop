"""Module 6: reproducible hands-on workshop. Run --live to use configured APIs."""
import argparse,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from workshop import Search,answer,metrics,load_records,load_queries
from experiments import run,run_6

# Exercises: tool routing, descriptions, priority, multiple tools, prompt,
# interactive loop, error handling, memory and agent evaluation.
from tools import LogisticsTools,OfflineAgent
class LogisticsToolsEnhanced(LogisticsTools):
    def search_priority(self,query,priority):
        if priority not in ('Critical','High','Medium'):raise ValueError('Invalid priority')
        return answer(query,self.search,filters={'priority':priority})
def run_agent(query,max_iterations=5):return OfflineAgent(max_iterations).run(query)
def chat_with_memory(agent,user_message,session_id):return agent.run(user_message,session_id)
def solve():
    a=OfflineAgent();t=LogisticsToolsEnhanced();out={'1_2_routing':run_6()['cases'],
    '3_descriptions':{'lookup_shipment':'Exact shipment ID; no semantic lookup','statistics':'Counts from structured records'},
    '4_priority':t.search_priority('temperature excursion','Critical'),
    '5_multi_step':a.run('Find SHP-1002 and explain the cold chain issue'),
    '6_custom_prompt':'Read-only operations advisor; no shipment release authorization.',
    '7_loop_example':[a.run('Find SHP-1002'),a.run('What about that shipment?')],
    '8_missing':a.run('Find LOG-999'),'bonus_isolation':a.run('What about that shipment?','other')}
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--live',action='store_true');args=parser.parse_args()
    if args.live:run(6,True)
    else:
        result=solve();from workshop import save;save('06_solutions.json',result);print('Module 6: completed solution results in analysis/')
