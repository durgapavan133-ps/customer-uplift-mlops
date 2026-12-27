import unittest
import numpy as np
from fastapi.testclient import TestClient
from app import app, demo, evaluate

class Tests(unittest.TestCase):
    def test_learners(self):
        model, metrics = demo()
        self.assertEqual(set(metrics),{'S','T','X'})
        for m in metrics:
            p=model.predict(np.zeros((3,5)),m)
            self.assertEqual(p.shape,(3,))
            self.assertTrue(np.isfinite(p).all())
    def test_api(self):
        c=TestClient(app)
        self.assertEqual(c.get('/health').status_code,200)
        self.assertEqual(c.get('/metrics').status_code,200)
        self.assertEqual(c.post('/predict',json={'features':[0]*5}).status_code,200)
        self.assertEqual(c.post('/predict',json={'features':[0]}).status_code,422)
    def test_qini(self):
        m=evaluate(np.array([1,0,1,0]),np.array([1,0,0,1]),np.array([4,3,2,1]),k=.5)
        self.assertEqual(m['uplift_at_20_percent'],1.0)
