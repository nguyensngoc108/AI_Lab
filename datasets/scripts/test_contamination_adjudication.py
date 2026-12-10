import unittest,json
from unittest.mock import patch
import adjudicate_contamination as a

class Tests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(a.validate_output(dict(classification='C2',same_task=True,distinctive_constraints=True,solution_leakage=False))['classification'],'C2')
    def test_inconsistent(self):
        with self.assertRaises(ValueError): a.validate_output(dict(classification='C0',same_task=True,distinctive_constraints=False,solution_leakage=False))
    def test_extra(self):
        with self.assertRaises(ValueError): a.validate_output(dict(classification='C1',same_task=False,distinctive_constraints=False,solution_leakage=False,reason='echo'))
    def test_type(self):
        with self.assertRaises(ValueError): a.validate_output(dict(classification='C1',same_task=0,distinctive_constraints=False,solution_leakage=False))
    def test_error(self):
        with patch.object(a,'api',side_effect=RuntimeError):
            j,status=a.judge(dict(candidate='fictional candidate',reference_text='fictional reference'))
        self.assertEqual((j['classification'],status),('C1','error_requires_review'))
    def test_success(self):
        response=dict(model=a.MODEL,done=True,done_reason='stop',prompt_eval_count=50,message=dict(content=json.dumps(dict(classification='C0',same_task=False,distinctive_constraints=False,solution_leakage=False))))
        with patch.object(a,'api',return_value=response) as mock:
            j,status=a.judge(dict(candidate='fictional candidate',reference_text='fictional reference'))
        self.assertEqual(status,'model_preliminary'); self.assertEqual(mock.call_args.args[0],'/api/chat'); self.assertFalse(mock.call_args.args[1]['stream'])
    def test_endpoint(self):
        with self.assertRaises(ValueError): a.api('/api/generate')
if __name__=='__main__': unittest.main()
