import unittest,sys,json,re,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'modules/6_agentic_rag'))
import workshop as w
from tools import LogisticsTools,OfflineAgent
class WorkshopTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.s=w.Search();cls.records=w.load_records();cls.tools=LogisticsTools()
 def test_catalog_size_and_ids(self):
  self.assertEqual(len(self.records),20);self.assertEqual(len({r['record_id'] for r in self.records}),20);self.assertEqual(len({r['shipment_id'] for r in self.records}),20)
 def test_query_labels_valid(self):
  self.assertEqual(len(w.load_queries()),15);ids={r['record_id'] for r in self.records}
  for q in w.load_queries():self.assertTrue(q['expected_facts']);self.assertTrue(set(q['relevant_record_ids'])<=ids)
 def test_chunks_make_progress(self):
  for strategy in ('fixed','recursive','semantic','structure'):
   self.assertTrue(all(w.chunks('hello world '*100,50,15,strategy)))
 def test_invalid_overlap(self):
  with self.assertRaises(ValueError):w.chunks('abc',3,3)
 def test_vector_retrieval(self):self.assertEqual(self.s.rank('container missed vessel cutoff')[0]['id'],'LOG-001')
 def test_unique_parent_retrieval(self):
  ids=[h['id'] for h in w.Search(size=180).rank('temperature logger',5)];self.assertEqual(len(ids),len(set(ids)))
 def test_metadata_filter(self):
  for h in self.s.rank('temperature logger',5,filters={'category':'Cold Chain','priority':'Critical'}):self.assertEqual((h['category'],h['priority']),('Cold Chain','Critical'))
 def test_rrf_scale(self):self.assertTrue(w.answer('reefer power handover',self.s,method='hybrid')['sources'])
 def test_tree_branch_bound(self):self.assertLessEqual(len({x['category'] for x in self.s.rank('truck delay and warehouse',5,'tree',branch_factor=1)}),1)
 def test_metrics(self):
  m=w.metrics(['LOG-001','LOG-002','LOG-003'],['LOG-001','LOG-002'],3);self.assertAlmostEqual(m['precision'],2/3);self.assertEqual(m['recall'],1);self.assertAlmostEqual(m['f1'],.8)
 def test_citation_exact(self):
  a=w.answer('missing material certificate',self.s);by={r['record_id']:r for r in self.records}
  for rid in a['sources']:self.assertIn(f"{by[rid]['resolution']} [{rid}]",a['answer'])
 def test_positive_recall(self):self.assertGreaterEqual(w.evaluate(self.s)['means']['recall'],.9)
 def test_out_of_domain_abstention(self):self.assertTrue(w.answer('orbital period of Neptune',self.s,threshold=.15)['abstained'])
 @unittest.expectedFailure
 def test_hard_negative_scope(self):self.assertTrue(w.answer('What is the current fuel surcharge for carrier X?',self.s,threshold=.15)['abstained'])
 def test_lookup_exact(self):self.assertEqual(self.tools.lookup_shipment('SHP-1002')[0]['record_id'],'LOG-002');self.assertEqual(self.tools.lookup_shipment('SHP-9999'),[])
 def test_invalid_id(self):
  with self.assertRaises(ValueError):self.tools.lookup_shipment('bad-id')
 def test_statistics(self):self.assertEqual(sum(self.tools.statistics()['by_category'].values()),20)
 def test_agent_tool_sequence(self):self.assertEqual(OfflineAgent().run('Find SHP-1002 and explain the issue')['tools'],['lookup_shipment','search_records'])
 def test_agent_memory_isolation(self):
  a=OfflineAgent();a.run('Find SHP-1002','A');self.assertEqual(a.run('What about that shipment?','A')['tools'],['lookup_shipment']);self.assertNotIn('lookup_shipment',a.run('What about that shipment?','B')['tools'])
 def test_agent_budget(self):self.assertEqual(OfflineAgent(0).run('How many records?')['status'],'budget_exceeded')
 def test_json_persistence(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'snapshot.json';self.s.persist(p);self.assertEqual(w.Search(json.loads(p.read_text())).rank('vessel cutoff'),self.s.rank('vessel cutoff'))
 def test_gate(self):self.assertEqual(w.release_gate({'recall':.5,'citation_valid':1,'extractive_groundedness':1,'exact_fact_coverage':1}),'BLOCK')
if __name__=='__main__':unittest.main()
