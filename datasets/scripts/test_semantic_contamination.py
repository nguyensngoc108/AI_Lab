import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import screen_semantic_contamination as s
import build_protected_manifest as m
class Tests(unittest.TestCase):
    def test_windows(self):
        t='x'*4000; w=s.windows(t); self.assertEqual(w[0],t[:1800]); self.assertEqual(sum(map(len,w))-250*(len(w)-1),len(t))
    def test_passages(self): self.assertEqual(s.query_parts('one\n\ntwo'),['one','two'])
    def test_rank(self):
        q=np.array([[1.,0.],[0.,1.]]); d=np.array([[0.,1.],[1.,0.],[-1.,0.]])
        self.assertEqual(s.rank(q,d,np.array([0,0,1]),2),[(0,1.),(1,0.)])
    def test_lexical(self):
        t='a distinctive sentence about a fictional engineering task'; idx=s.index([t,'unrelated']); self.assertIn(0,s.deterministic([t],idx,np.array([0,1])))
    def test_ast(self):
        a='def f(x):\n    y=x+2\n    return y*3'; b='def g(z):\n    v=z+2\n    return v*3'; self.assertTrue(s.ast_keys(a)&s.ast_keys(b))
    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            v=[1.]+[0.]*4095
            with patch.object(s,'api',return_value={'model':s.c.MODEL,'embeddings':[v]}) as api:
                c=s.Cache(Path(d)); a=c.many(['abc']); b=c.many(['abc']); self.assertEqual(api.call_count,1); np.testing.assert_array_equal(a,b)
    def test_records(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.jsonl'; p.write_text('{"prompt":"hello","nested":{"answer":"world"}}\n'); self.assertEqual(s.records(p),[['hello','world']])
    def test_manifest_path(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): m.safe(Path(d),'../escape')
    def test_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x'; p.write_text('x'); m.checked(p,m.sha(p)); p.write_text('y');
            with self.assertRaises(ValueError): m.checked(p,'0'*64)
    def test_groups(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'evaluation'; p.mkdir(); (p/'x.jsonl').write_text('{"a":"first"}\n{"a":"second"}\n'); t,g,mp,st=s.protected(Path(d),{'evaluation/x.jsonl':{'class':'task'}}); self.assertEqual(t,['first','second']); self.assertEqual(len(mp),2)
if __name__=='__main__': unittest.main()
