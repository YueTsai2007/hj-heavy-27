import unittest
from loop105 import Controller,goal,np,estimate,reproj,move,D
class Offline(unittest.TestCase):
    def test_loss(self):
        c=Controller(goal)
        for data,state in [(goal,'ACQUIRE'),(goal,'HOLD'),(goal,'HOLD'),(None,'LOST'),
                           (goal,'ACQUIRE'),(goal,'HOLD'),(goal,'HOLD'),(goal,'HOLD'),(goal,'READY')]:
            _,command,tag=c.step(data)
            self.assertEqual(tag,state)
            np.testing.assert_array_equal(command,0)
    def test_jump(self):
        c=Controller(goal)
        c.step(goal)
        _,u,t=c.step(goal+[0,70,14*D])
        self.assertEqual(t,'ACQUIRE')
        self.assertFalse(u.any())
    def test_reprojection(self):
        for idx in (np.r_[0:30:5,30:37],np.r_[0,5,25,30:37]):
            for s in (goal,np.array([800.,75.,.15])):
                np.testing.assert_allclose(estimate((idx,reproj(s,idx))),s,atol=.00001)
    def test_ideal_loop(self):
        c=Controller(goal)
        s=np.array([790.,90.,-.15])
        for _ in range(55):
            _,u,state=c.step(s)
            s=move(s,u)
            if state=='READY':break
        self.assertEqual(state,'READY')
        self.assertTrue(np.all(abs(s-goal)<[15,10,2*D]))
if __name__=='__main__':unittest.main()
