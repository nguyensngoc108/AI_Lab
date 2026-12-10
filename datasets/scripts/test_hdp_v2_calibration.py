import unittest
from pathlib import Path
import numpy as np
from unittest.mock import patch
import tempfile
import calibrate_semantic_threshold as c

BASE=Path(__file__).resolve().parents[1]/'calibration'/'hdp_v2'
class Tests(unittest.TestCase):
    def test_dataset(self):
        a=c.read_split(BASE,'selection'); b=c.read_split(BASE,'holdout')
        self.assertEqual(len(a)+len(b),300)
        self.assertFalse({x['family_id'] for x in a}&{x['family_id'] for x in b})
        self.assertFalse({x['reference'] for x in a}&{x['reference'] for x in b})
        self.assertEqual(len(c.refs(a)),40)
    def test_vector_validation(self):
        self.assertRaises(ValueError,c.normalize_vectors,np.zeros((1,c.DIM)),1)
        self.assertRaises(ValueError,c.normalize_vectors,np.ones((1,3)),1)
        self.assertRaises(ValueError,c.normalize_vectors,np.full((1,c.DIM),np.nan),1)
        self.assertAlmostEqual(float(np.linalg.norm(c.normalize_vectors(np.ones((1,c.DIM)),1))),1.0,places=5)
    def test_passages(self):
        self.assertEqual(c.passages('one\n\ntwo'),['one','two'])
        text='Question\n```python\nx=1\n\ny=2\n```'
        self.assertEqual(c.passages(text),[text])
    def test_lexical(self):
        self.assertTrue(c.lexical(c.lex_features('Same question?'),c.lex_features('same QUESTION')))
        self.assertFalse(c.lexical(c.lex_features('cat'),c.lex_features('dog')))
        self.assertTrue(c.lexical(c.lex_features('one two three four five six seven eight nine ten eleven twelve extra'),c.lex_features('prefix one two three four five six seven eight nine ten eleven twelve')))
    def test_ast(self):
        a='```python\ndef a(x):\n    return [n+2 for n in x]\n```'
        b='```python\ndef b(y):\n    return [v+2 for v in y]\n```'
        d=b.replace('+2','+3')
        self.assertIsNotNone(c.ast_signature(a)); self.assertEqual(c.ast_signature(a),c.ast_signature(b)); self.assertNotEqual(c.ast_signature(a),c.ast_signature(d))
    def test_metrics_and_union(self):
        r=c.read_split(BASE,'selection'); d=c.refs(r); y,t=c.truth(r,d)
        perfect=np.zeros((len(r),len(d)),bool); perfect[np.arange(len(r))[y],t[y]]=True
        m=c.metrics(perfect,r,d); self.assertEqual(m['recall'],1); self.assertEqual(m['negative_fpr'],0); self.assertTrue(c.meets(m))
        raw=np.zeros_like(perfect,dtype=float)
        for method in ('raw','instructed','passage','hybrid'):
            self.assertTrue(np.array_equal(c.flagged(raw,perfect,method,.9,1),perfect))
        # A positive query whose target is missed cannot be counted as a hit merely because a distractor is returned.
        i=np.flatnonzero(y)[0]; perfect[i,t[i]]=False; perfect[i,(t[i]+1)%len(d)]=True
        self.assertEqual(c.metrics(perfect,r,d)['target_hits'],97)
    def test_mocked_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(c,'api',return_value={'model':c.MODEL,'embeddings':[[1.0]*c.DIM,[2.0]*c.DIM]}) as call:
                e=c.Embedder(Path(tmp)); v=e.many(['x','y','x']); w=e.many(['y','x'])
                self.assertEqual(call.call_count,1); self.assertEqual(v.shape,(3,c.DIM)); self.assertTrue(np.allclose(v[1],w[0])); self.assertFalse(call.call_args.args[1]['truncate'])
    def test_selection(self):
        r=c.read_split(BASE,'selection'); d=c.refs(r); y,t=c.truth(r,d)
        scores=np.zeros((len(r),len(d)),float); scores[np.arange(len(r))[y],t[y]]=.8
        with patch.dict(c.CONFIG,{'top_k':[1,3],'thresholds':[.5,.9]}):
            best, all_results=c.select_best({'raw':scores},np.zeros_like(scores,bool),r,d)
        self.assertTrue(best['selection_targets_met']); self.assertEqual(best['threshold'],.5); self.assertEqual(best['top_k'],1); self.assertEqual(len(all_results),4)
    def test_identity(self):
        with patch.object(c,'api',side_effect=[{'version':c.VERSION},{'models':[{'name':c.MODEL,'digest':c.DIGEST}]}]):
            self.assertEqual(c.identity()['digest'],c.DIGEST)
        with patch.object(c,'api',side_effect=[{'version':'changed'},{'models':[{'name':c.MODEL,'digest':c.DIGEST}]}]):
            self.assertRaises(ValueError,c.identity)
if __name__=='__main__': unittest.main()
