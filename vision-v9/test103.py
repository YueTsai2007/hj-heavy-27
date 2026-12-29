import unittest
from pose103 import *
from fusion94 import run

class Audit(unittest.TestCase):
    def test_flat(self):
        self.assertEqual(correction(np.zeros((21,7))),0)
    def test_disagreement(self):
        s=np.zeros((21,7));s[14,:3]=1
        self.assertEqual(correction(s),0)
        s[14,3:]=1
        self.assertEqual(correction(s),8)
        z=np.array([0.,0.,0.,0.,0.,600.])
        np.testing.assert_equal(guarded_pose(z,s,False)[0],z)
        self.assertAlmostEqual(guarded_pose(z,s,True)[0][1],np.radians(8))
    def test_geometry(self):
        d=dict(np.load('09d93.npz'))
        z=np.array([.12,-.23,.02,10.,-25.,600.])
        p=np.column_stack([project(d,z),np.ones(37)])
        choices=solve(d,p)
        for j in (0,2):
            self.assertLess(norm(choices[j]-z),1e-4)
        self.assertTrue(np.isnan(solve(d,p*0)).all())
    def test_replay(self):
        for k in ['f9e','09d']:
            d,ids,z,fl,s,a,out=analyze(k)
            g=fl[:,1]
            self.assertEqual(sum(g),181 if k=='f9e' else 1098)
            self.assertFalse(any(correction(t) for t in s[g]))
            np.testing.assert_equal(np.isfinite(out),np.isfinite(z))
            np.testing.assert_allclose(adaptive(d,np.ones_like(z))[0],run(d)[0],equal_nan=True)
            p,y=forecast(d,z)
            np.testing.assert_allclose(y[:500],forecast(d,z[:500])[1],equal_nan=True)
            self.assertLessEqual(np.nanmax(norm(y-p,axis=1)),2.00001)
            probe,joint=[np.loadtxt(k+n+'103.csv',delimiter=',',skiprows=1) for n in ['probe','joint']]
            np.testing.assert_equal(probe[:,:3],joint[joint[:,1]!=0,:3])
            np.testing.assert_equal(np.unique(probe[:,0]),ids[g&~fl[:,0]])
            for arr in (probe,joint):
                np.testing.assert_equal(abs(arr[:,1]+arr[:,3]),arr[:,4])
if __name__=='__main__':unittest.main()
