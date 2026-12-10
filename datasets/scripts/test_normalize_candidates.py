import unittest
import hashlib
from normalize_candidates import normalize, chain_for, plain, candidate_identity

class Tests(unittest.TestCase):
    def test_dolly(self):
        turns,_=normalize('dolly-15k-v1',{'instruction':'Q','context':'C','response':'A'})
        self.assertEqual(turns[0]['content'],'Q\n\nContext:\nC')
    def test_gsm(self):
        turns,_=normalize('gsm8k-train',{'question':'Q','answer':'#### 2'})
        self.assertEqual(turns[1]['content'],'#### 2')
    def test_html(self):
        self.assertIn('a < b',plain('<pre><code>a &lt; b</code></pre>'))
        self.assertNotIn('bad',plain('<script>bad</script><p>ok</p>'))
    def test_chain(self):
        messages={'u':{'message_id':'u','role':'prompter','lang':'en','text':'Q'},'a':{'message_id':'a','role':'assistant','lang':'en','text':'A','parent_id':'u'}}
        self.assertEqual(len(chain_for('a',messages)),2)
        messages['a']['review_result']=False
        with self.assertRaises(ValueError): chain_for('a',messages)
    def test_cycle(self):
        with self.assertRaises(ValueError): chain_for('a',{'a':{'parent_id':'a'}})
    def test_empty(self):
        with self.assertRaises(ValueError): normalize('gsm8k-train',{'question':'','answer':'A'})
    def test_dolly_identity(self):
        source='dolly-15k-v1'; rid=hashlib.sha256(b'Q').hexdigest()[:20]
        a={'source_id':source,'record_id':rid,'instruction':'Q','response':'A'}
        b=dict(a,response='B'); seen={}
        h1,d1,r1=candidate_identity(source,a,seen)
        h2,d2,r2=candidate_identity(source,b,seen)
        self.assertNotEqual(h1,h2)
        self.assertEqual((d1,r1,d2,r2),(False,False,False,True))
        self.assertEqual(candidate_identity(source,a,seen),(h1,True,False))
    def test_invalid_dolly_id(self):
        with self.assertRaises(ValueError): candidate_identity('dolly-15k-v1',{'source_id':'dolly-15k-v1','record_id':'bad','instruction':'Q'}, {})
    def test_non_dolly_repeated_id(self):
        source='gsm8k-train'; row={'source_id':source,'record_id':'id'}; seen={}
        candidate_identity(source,row,seen)
        with self.assertRaises(ValueError): candidate_identity(source,row,seen)
    def test_source_mismatch(self):
        with self.assertRaises(ValueError): candidate_identity('gsm8k-train',{'source_id':'other','record_id':'id'}, {})
if __name__=='__main__': unittest.main()
