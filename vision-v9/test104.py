import unittest,tempfile
from ibvs104 import *
from reference104 import capture,evaluate,profile

class Check(unittest.TestCase):
    def test_goal(self):
        for scale in [.95,1,1.05]:
            p=project(goal,X,f*scale)
            np.testing.assert_allclose(combined(p,p),goal,atol=1e-6)
            for j,e in enumerate(np.diag([15.,10.,.06])):
                for sign in (-1,1):
                    z=combined(project(goal+sign*e,X,f*scale),p)
                    self.assertGreater((z-goal)[j]*sign,0)
    def test_insufficient(self):
        self.assertIsNone(combined(None,target))
        self.assertIsNone(combined(target[:4],target))
        self.assertIsNone(combined(target*0,target))
        with self.assertRaises(ValueError):reference([])
    def test_stops(self):
        a=np.zeros(100,bool)
        for b in (a,~a):
            self.assertEqual(trial(2,available=a,bearing=b,mix=True)[3],'timeout')
    def test_reference(self):
        x=np.load('f9epixels104.npz')
        p=np.concatenate([x['panel'],x['slots']],axis=1)
        i=np.where(np.isfinite(p).all((1,2)))[0][0]
        a=np.repeat(p[i:i+1],7,axis=0)
        key=profile('sample',(1280,592),(0,0,1280,592),'fixed','mount1')
        with tempfile.TemporaryDirectory() as folder:
            path=folder+'/ref.npz'
            with self.assertRaises(ValueError):capture(path,a,key)
            capture(path,a,key,verified=True)
            np.testing.assert_allclose(evaluate(path,p[i],key)[:5],0)
            self.assertIsNone(evaluate(path,p[i],None))
            self.assertIsNone(evaluate(path,p[i],profile('sample',(1280,592),(0,0,1280,592),'changed','mount1')))
            a[:3]+=20
            with self.assertRaises(ValueError):capture(path,a,key,verified=True)
if __name__=='__main__':unittest.main()
