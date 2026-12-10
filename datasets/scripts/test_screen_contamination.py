import tempfile
import unittest
from pathlib import Path
from screen_contamination import compare, features, checked, digest, draft_parts, segments, text_fields

class Tests(unittest.TestCase):
    def test_exact(self): self.assertEqual(compare(features('hello'),features('hello')),('exact',1.0))
    def test_normalized(self): self.assertEqual(compare(features('HELLO, World!'),features('hello world')),('normalized',1.0))
    def test_containment(self):
        s='one two three four five six seven eight nine ten eleven twelve thirteen fourteen'
        self.assertEqual(compare(features(s),features('intro words '+s+' extra words'))[0],'containment')
    def test_unrelated(self): self.assertIsNone(compare(features('apple pear orange'),features('database index query')))
    def test_nested(self): self.assertEqual(list(text_fields({'id':'x','prompt':{'content':'actual question'}})),['actual question'])
    def test_draft_boundary(self):
        with self.assertRaises(ValueError): draft_parts({'status':'approved','messages':[]})
    def test_multiturn(self):
        r={'status':'draft','messages':[{'content':'first'},{'content':'second'}]}
        self.assertEqual(draft_parts(r),['first','second','first\nsecond'])
    def test_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'f'; p.write_text('x'); h=digest(p); checked(p,h); p.write_text('y')
            with self.assertRaises(ValueError): checked(p,h)

if __name__=='__main__': unittest.main()
