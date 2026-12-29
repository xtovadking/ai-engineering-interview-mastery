import unittest
import torch
import torch.nn.functional as F
from eaep.optimization.efficient import distillation_loss

class Distillation(unittest.TestCase):
    def test_student_gradient_and_frozen_teacher(self):
        student=torch.tensor([[1.,-1.],[.2,.3]],requires_grad=True)
        teacher=torch.tensor([[3.,-2.],[-2.,3.]],requires_grad=True)
        targets=torch.tensor([0,1])
        loss=distillation_loss(student,teacher,targets,temperature=2.,alpha=.5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertIsNone(teacher.grad)
        with torch.no_grad():
            improved=student-.1*student.grad
            self.assertLess(distillation_loss(improved,teacher,targets,2.,.5),loss)
    def test_hard_and_soft_endpoints(self):
        s=torch.tensor([[2.,-1.]])
        t=torch.tensor([[1.,3.]])
        y=torch.tensor([0])
        self.assertTrue(torch.allclose(distillation_loss(s,t,y,2.,0.),F.cross_entropy(s,y)))
        expected=4*F.kl_div(F.log_softmax(s/2,dim=-1),F.softmax(t/2,dim=-1),reduction="batchmean")
        self.assertTrue(torch.allclose(distillation_loss(s,t,y,2.,1.),expected))
