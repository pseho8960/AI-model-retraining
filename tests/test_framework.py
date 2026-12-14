import unittest
import numpy as np
from retraining import ActionPolicy, compute, membership_weights

class FrameworkTests(unittest.TestCase):
    def test_kernel_parity(self):
        ids, a = membership_weights([0,1],[1,2])
        p=np.array([.4,.6])
        x=np.array([[1,4],[1,2]])
        z=np.array([[1,2],[3,2],[1,4]])[ids]
        y=np.array([0,1,1])[ids]
        pr=np.array([.7,.6,.2])[ids]
        e=compute(p,x,pr,y,z,a)
        expected=((x[:,None,:]==z[None,:,:]).mean(axis=2))@(a*(y-pr))
        np.testing.assert_allclose(e.v,expected)
        np.testing.assert_allclose(e.C+e.H,e.F)
        s=e.summary()
        self.assertAlmostEqual(s["U"],s["C"]**2/s["F"])
    def test_policy(self):
        p=ActionPolicy()
        self.assertFalse(p.observe("A",0,.001).update)
        self.assertTrue(p.observe("A",1,.002).update)
        self.assertFalse(p.observe("B",2,.000001).update)
        d=p.observe("B",3,.00005)
        self.assertAlmostEqual(d.reference,.00001)
        self.assertTrue(d.update)
        self.assertFalse(p.observe("B",4,None,False).update)
        d=p.observe("B",5,.000001)
        self.assertFalse(d.update)
        self.assertAlmostEqual(d.value,.000001)
    def test_zero(self):
        p=ActionPolicy()
        self.assertFalse(p.observe("A",0,0).update)
        self.assertFalse(p.observe("A",1,1).update)
        self.assertFalse(p.observe("A",2,0).update)

if __name__=="__main__":
    unittest.main()
