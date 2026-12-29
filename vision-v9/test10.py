import unittest
from servo10 import *
class Bench(unittest.TestCase):
    def test_top_crop(self):
        self.assertLess(project(goal)[0,1],0)
        im=render(goal,np.random.default_rng(16),410,.9)
        self.assertLess(abs(detect(im)[0]-500),4)
        im[120:,:]=0
        self.assertIsNone(detect(im))
    def test_wrong_missing(self):
        im=render([830,0,0],np.random.default_rng(15),410,.9)
        im[120:,:]=0
        self.assertIsNone(detect(im))
    def test_no_input(self):
        r=trial(1,available=np.zeros(100,bool))
        self.assertEqual(r[3],'timeout')
        self.assertEqual(r[5],0)
    def test_unknown_focal(self):
        self.assertFalse(ready_depth(500,None))
        self.assertFalse(ready_depth(500,.05))
        self.assertTrue(ready_depth(500,.018))
    def test_coarse_cannot_confirm(self):
        for seed in range(10):
            r=trial(seed,available=np.zeros(100,bool),bearing=np.ones(100,bool),window=True)
            self.assertEqual(r[3],"timeout")
    def test_goal(self):
        np.testing.assert_allclose(command(goal,True),0)
        np.testing.assert_allclose(move(goal,np.zeros(3)),goal)
if __name__=='__main__':unittest.main()
