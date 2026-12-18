import unittest,tempfile
from pathlib import Path
import cv2,numpy as np,torch
from pipeline import curate,split_data,preprocess,FireCNN,metric_dict
from make_demo import generate

class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.root=generate(cls.tmp.name); cls.df,cls.log=curate(cls.root)
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_curation(self): self.assertEqual((len(self.df),self.log['duplicates'],self.log['invalid']),(160,1,1))
    def test_split(self):
        a,b,c=split_data(self.df); self.assertEqual((len(a),len(b),len(c)),(112,24,24)); self.assertFalse(set(a.hash)&set(c.hash)); self.assertFalse(set(b.hash)&set(c.hash))
    def test_preprocess(self):
        a=preprocess(np.zeros((40,50,3),np.uint8)); self.assertEqual(tuple(a.shape),(3,96,96)); self.assertTrue(torch.all(a==0))
    def test_augmentation(self):
        a=preprocess(np.full((40,50,3),100,np.uint8),True); self.assertTrue(0<=a.min()<=a.max()<=1)
    def test_forward(self): self.assertEqual(tuple(FireCNN()(torch.zeros((2,3,96,96))).shape),(2,))
    def test_metrics(self): self.assertEqual(metric_dict(np.array([0,1]),np.array([.2,.8]),.5)['f1'],1.)
if __name__=='__main__': unittest.main()
