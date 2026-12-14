"""Independent numerical checks for the E1 optimizer and candidate exposure."""
import numpy as np
import torch
from scipy.optimize import minimize

from study import solve, stage

rng = torch.Generator().manual_seed(42)
for i in range(60):
    p = torch.randn(17,7,3,generator=rng).softmax(1)
    if i%5==0:
        p[:,:,2] = p[:,:,0]
    if i%10==0:
        p[:,:,1] = p[:,:,0]
    student = torch.randn(17,7,generator=rng).softmax(1)
    if i%3==0:
        student = p[:,:,0]
    sol = solve(p,student)
    assert abs(sol.sum()-1)<1e-8 and sol.min()>=-1e-8 and sol.max()<=2/3+1e-8

    def objective(w):
        return np.square(p.numpy()@w-student.numpy()).sum()

    ref = minimize(objective,np.ones(3)/3,method='SLSQP',bounds=[(0,2/3)]*3,
                   constraints={'type':'eq','fun':lambda w:w.sum()-1},tol=1e-11)
    assert ref.success and abs(objective(sol)-ref.fun)<1e-7
for n in (50,100):
    for mode in ('E2','E3'):
        seq = [stage(i,n,mode) for i in range(1,n+1)]
        assert seq == sorted(seq,reverse=mode=='E3')
        assert [seq.count(k) for k in range(3)] == [3*n//10,4*n//10,3*n//10]
print('60 constrained fits and four schedules passed')
