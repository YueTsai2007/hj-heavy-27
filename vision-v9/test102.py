import unittest
from scale102 import *
from scan102 import edges
class Check(unittest.TestCase):
    def test_flat(self):
        x,v,*_=estimate(np.zeros((3,41,7)))
        self.assertFalse(v.any())
    def test_peaks(self):
        for h in [-.034,.021,.038]:
            s=np.exp(-((GRID-h)/.022)**2)
            x,v,*_=estimate(np.tile(s[None,:,None],(3,1,7)))
            self.assertTrue(v.all())
            np.testing.assert_allclose(x,h,atol=.00015)
    def test_replay(self):
        for k in ['f9e','09d']:
            d,ids,s,z,flags=inputs(k)
            self.assertEqual(edges(d).shape,(30,9,3))
            x,v,*_=estimate(s)
            vis=np.load(k+'102.npz')['vis']
            self.assertFalse((vis[1]&~vis[0]).any())
            np.testing.assert_allclose(smooth(ids,x,v,.08)[:100],smooth(ids[:100],x[:100],v[:100],.08))
            t=np.loadtxt(k+'stress102.csv',delimiter=',',skiprows=1)
            old=np.loadtxt(k+'probe101.csv',delimiter=',',skiprows=1)
            control=np.loadtxt(k+"control102.csv",delimiter=",",skiprows=1)
            np.testing.assert_equal(control[::3,0],ids[flags[:,0] & (ids%4==0)])
            self.assertFalse(set(old[:,0]) & set(control[:,0]))
            np.testing.assert_equal(t[::3,0],old[:,0])
            np.testing.assert_equal(t[1::3,2],old[:,3])
            np.testing.assert_equal(t[2::3,2],old[:,4])
            self.assertTrue((t[:,3]<=t[:,2]).all())
            self.assertTrue((t[::3,3]==1).all())
if __name__=='__main__':unittest.main()
