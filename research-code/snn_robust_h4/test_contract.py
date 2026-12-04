import unittest
from evaluate import calibrate,audit,metrics
class Contract(unittest.TestCase):
 def test_threshold(self):
  cal=[dict(label=0,condition='clean',split='calibration',score=i/10) for i in range(10)]
  t=calibrate(cal,.1); self.assertEqual(t,.8)
  rows=[dict(sample_id=str(i),ancestor_id=str(i),label=i%2,condition='h265',split='development_test',score=s,unseen=True) for i,s in enumerate([.8,.9,.9,.7])]
  audit(rows,{'train'},{'cal'},{'h264_light'})
  self.assertEqual(metrics(rows,t)['h265']['fpr'],.5)
  self.assertEqual(metrics(rows,t)['h265']['recall'],.5)
  with self.assertRaises(ValueError): audit(rows,{'0'},set(),set())
  rows[0]['split']='final'
  with self.assertRaises(ValueError): audit(rows,set(),set(),set())

class Rejections(unittest.TestCase):
 def test_bad_inputs(self):
  base=dict(sample_id='x',ancestor_id='a',label=0,condition='seen',split='development_test',score=.1,unseen=False)
  cases=[([base,base],set(),set(),{'seen'}),([dict(base,score=float('nan'))],set(),set(),{'seen'}),([base],{'z'},{'z'},{'seen'}),([dict(base,unseen=True)],set(),set(),{'seen'})]
  for args in cases:
   with self.assertRaises(ValueError): audit(*args)
  with self.assertRaises(ValueError): metrics([base],float('nan'))

if __name__=='__main__': unittest.main()
