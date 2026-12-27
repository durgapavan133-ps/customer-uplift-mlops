"""Reproducible uplift modeling demo with randomized treatment and a prediction API."""
from functools import lru_cache
import argparse
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def synthetic(n=6000, seed=42):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, 5))
    t = r.integers(0, 2, n)
    p0 = sigmoid(-1.8 + .8*x[:,0] - .5*x[:,1])
    p1 = sigmoid(-1.8 + .8*x[:,0] - .5*x[:,1] + .8*x[:,2] + .6*x[:,3])
    y = r.binomial(1, np.where(t, p1, p0))
    return x, t, y

def from_csv(path):
    df = pd.read_csv(path)
    columns = sorted(c for c in df.columns if c.startswith('f') and c[1:].isdigit())
    if not columns or not {'treatment','conversion'} <= set(df):
        raise ValueError('Expected f0..fN, treatment and conversion columns.')
    return df[columns].to_numpy(float), df.treatment.to_numpy(int), df.conversion.to_numpy(int)

def clf():
    return HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=15, random_state=41)

def reg():
    return HistGradientBoostingRegressor(max_iter=65, max_leaf_nodes=15, random_state=41)

class Uplift:
    def fit(self, x, t, y):
        self.features = x.shape[1]
        self.e = float(t.mean())
        if not 0 < self.e < 1:
            raise ValueError('Both treatment groups are required')
        self.s = clf().fit(np.c_[x, t], y)
        self.m0 = clf().fit(x[t==0], y[t==0])
        self.m1 = clf().fit(x[t==1], y[t==1])
        d0 = self.m1.predict_proba(x[t==0])[:,1] - y[t==0]
        d1 = y[t==1] - self.m0.predict_proba(x[t==1])[:,1]
        self.x0 = reg().fit(x[t==0], d0)
        self.x1 = reg().fit(x[t==1], d1)
        return self

    def predict(self, x, learner="T"):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != self.features or not np.isfinite(x).all():
            raise ValueError(f'Expected finite vectors with {self.features} features.')
        if learner == 'S':
            return self.s.predict_proba(np.c_[x,np.ones(len(x))])[:,1] - self.s.predict_proba(np.c_[x,np.zeros(len(x))])[:,1]
        if learner == 'T':
            return self.m1.predict_proba(x)[:,1] - self.m0.predict_proba(x)[:,1]
        if learner == 'X':
            return self.e*self.x0.predict(x) + (1-self.e)*self.x1.predict(x)
        raise ValueError('Unknown learner')

def evaluate(t, y, scores, k=.2):
    order = np.argsort(-scores)
    t, y = t[order], y[order]
    a, b = np.cumsum(t), np.cumsum(1-t)
    gain = np.cumsum(t*y) - np.cumsum((1-t)*y)*np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b>0)
    frac = np.linspace(0,1,len(y)+1)
    qini = np.trapezoid(np.r_[0,gain] - frac*gain[-1], frac) / len(y)
    n = max(1,int(k*len(y)))
    mask = t[:n]==1
    uplift = float(y[:n][mask].mean()-y[:n][~mask].mean()) if mask.any() and (~mask).any() else None
    return {'qini_per_observation':float(qini),'uplift_at_20_percent':uplift}

def train(data=None):
    x,t,y = synthetic() if data is None else data
    xtr,xte,ttr,tte,ytr,yte = train_test_split(x,t,y,test_size=.3,random_state=42,stratify=t*2+y)
    model = Uplift().fit(xtr,ttr,ytr)
    return model,{m:evaluate(tte,yte,model.predict(xte,m)) for m in ('S','T','X')}

@lru_cache
def demo():
    return train()

app = FastAPI(title='Customer Uplift Modeling',description='Synthetic randomized-treatment demo; not a claim of real business lift.')
class Prediction(BaseModel):
    features: list[float]
    learner: str = 'T'

@app.get('/health')
def health():
    return {'status':'ok','dataset':'synthetic demo'}

@app.get('/metrics')
def metrics():
    return {'dataset':'synthetic, held-out 30%','learners':demo()[1]}

@app.post('/predict')
def predict(body: Prediction):
    try: return {'learner':body.learner,'estimated_uplift':float(demo()[0].predict([body.features],body.learner)[0])}
    except ValueError as e: raise HTTPException(422,str(e))

if __name__ == '__main__':
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv',help='Optional locally obtained Criteo-style randomized dataset')
    args=parser.parse_args()
    print(json.dumps(train(from_csv(args.csv) if args.csv else None)[1],indent=2))
