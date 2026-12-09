"""Exact expected number of activations before exit or killing (Lemma 3.2(2)).

Solves the linear system for E_x[N] on the cube |x|_inf < R and compares with
the bound 2dR^2.  Needs numpy and scipy.  Usage: python3 check_activations.py
"""
import itertools, numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
def run(d,R,h):
    th=2*h/(h+2)
    pts=[x for x in itertools.product(range(-R+1,R),repeat=d) if sum(map(abs,x))>=2]
    idx={x:i for i,x in enumerate(pts)}
    n=len(pts); A=lil_matrix((n,n)); b=np.ones(n)
    for x,i in idx.items():
        dirs=[]
        for a in range(d):
            for s in (-1,1):
                y=list(x); y[a]+=s; dirs.append(tuple(y))
        c=sum(1 for y in dirs if sum(map(abs,y))==1)
        r=2*(2*d-c)+h*c
        A[i,i]+=1
        nullp=(r-(2*d-c)-th*c)/r
        A[i,i]-=nullp
        for y in dirs:
            if sum(map(abs,y))==1: continue
            if max(map(abs,y))>=R: continue
            A[i,idx[y]]-=1/r
    E=spsolve(A.tocsr(),b)
    return max(E[idx[(2,)+(0,)*(d-1)]],E[idx[(1,1)+(0,)*(d-2)]]), max(E)
for d,R in [(3,3),(3,6),(3,10)]:
    for h in (1,2):
        print(d,R,h,'E N from S (max):%.1f  max over cube:%.1f  bound 2dR^2=%d'%(*run(d,R,h),2*d*R*R))
