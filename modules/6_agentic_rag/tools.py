"""Read-only domain tools and a bounded deterministic agent for offline teaching."""
import sys,re
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from workshop import Search,load_records,answer
class LogisticsTools:
    def __init__(self):self.records=load_records();self.search=Search(self.records)
    def search_records(self,question,k=3):
        if not isinstance(question,str) or not question.strip() or not 1<=k<=10:raise ValueError('Invalid search arguments')
        return answer(question,self.search,k)
    def lookup_shipment(self,shipment_id):
        if not re.fullmatch(r'SHP-\d{4}',shipment_id.upper()):raise ValueError('Expected SHP-####')
        return [r for r in self.records if r['shipment_id']==shipment_id.upper()]
    def lookup_record(self,record_id):
        if not re.fullmatch(r'LOG-\d{3}',record_id.upper()):raise ValueError('Expected LOG-###')
        return [r for r in self.records if r['record_id']==record_id.upper()]
    def filter_records(self,category='',priority='',hub=''):
        return [r for r in self.records if all(not v or r[k].casefold()==v.casefold() for k,v in [('category',category),('priority',priority),('hub',hub)])]
    def statistics(self):
        return {'total':len(self.records),'by_category':dict(Counter(r['category'] for r in self.records)),'by_priority':dict(Counter(r['priority'] for r in self.records)),'by_hub':dict(Counter(r['hub'] for r in self.records))}
class OfflineAgent:
    def __init__(self,max_iterations=5):self.tools=LogisticsTools();self.max_iterations=max_iterations;self.history={}
    def run(self,query,session_id='default'):
        if not isinstance(query,str) or not query.strip():raise ValueError('Expected a non-empty query')
        q=query.lower();steps=[];outputs=[];prior=self.history.get(session_id,''); lookup=re.search(r'\b(SHP-\d{4}|LOG-\d{3})\b',query,re.I)
        if not lookup and re.search(r'\b(it|that shipment|that record)\b',q):lookup=re.search(r'\b(SHP-\d{4}|LOG-\d{3})\b',prior,re.I)
        if lookup:
            ref=lookup[0].upper();tool='lookup_shipment' if ref.startswith('SHP') else 'lookup_record';steps.append(tool);outputs.append(getattr(self.tools,tool)(ref));self.history[session_id]=ref
        if any(s in q for s in ('how many','statistics','count by','breakdown')):steps.append('statistics');outputs.append(self.tools.statistics())
        cats=[c for c in self.tools.statistics()['by_category'] if c.lower() in q];pr=next((p for p in ('Critical','High','Medium') if re.search(r'\b'+p.lower()+r'\b',q)),'')
        if not lookup and (pr or ('list' in q and cats)):
            steps.append('filter_records');outputs.append(self.tools.filter_records(cats[0] if cats else '',pr))
        if not steps or ('explain' in q or 'what controls' in q) and lookup:
            if lookup and outputs[0]:query+=' '+outputs[0][0]['title']
            steps.append('search_records');outputs.append(self.tools.search_records(query))
        if len(steps)>self.max_iterations:return {'tools':[],'results':[],'status':'budget_exceeded'}
        return {'tools':steps,'results':outputs,'status':'ok'}
