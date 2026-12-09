"""Infinite-lattice rates by Bessel integration and finite-cube Dirichlet checks."""
import argparse
from functools import cache
from itertools import combinations_with_replacement, permutations, product
from math import prod
import numpy as np
from scipy.integrate import quad
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import ive


def orbit(x):
    return tuple(sorted(map(abs, x), reverse=True))


def images(x):
    return sorted({tuple(a*b for a,b in zip(y, s)) for y in permutations(x)
                   for s in product((-1, 1), repeat=len(x))})


@cache
def green(x):
    # t = u^-2 removes the leading t^-3/2 tail in dimension three.
    def density(t):
        return len(x)*prod(ive(a, t) for a in x)
    near = quad(density, 0, 1, epsabs=2e-13)[0]
    far = quad(lambda u: 2*density(u**-2)/u**3, 0, 1, epsabs=2e-13)[0]
    return near + far


def infinite(d, weight):
    e = (1,) + (0,)*(d-1)
    reps = [(2,)+e[1:], (1,1)+e[2:]]
    def kernel(x, y):
        return green(orbit([a-b for a,b in zip(x,y)]))
    hit = np.array([green(x)/green(e) for x in reps])
    matrix = np.empty((2,2))
    for j, rep in enumerate(reps):
        shell = images(rep)
        g_edge = sum(kernel(e,y) for y in shell)
        for i, x in enumerate(reps):
            matrix[i,j] = (j+1)*(sum(kernel(x,y) for y in shell)-hit[i]*g_edge)/(2*d)
    h = np.linalg.solve(np.eye(2)-(1-weight)*matrix, 1-hit)
    return h, d*weight*(h[0]+(2*d-2)*h[1])


def cube(d, r, weight):
    states = [tuple(reversed(x)) for x in combinations_with_replacement(range(r),d)
              if sum(x)>=2]
    index = {x:i for i,x in enumerate(states)}
    row, col, values = [], [], []
    rhs = np.zeros(len(states))
    for i,x in enumerate(states):
        degree = 0
        for a,step in product(range(d),(-1,1)):
            n = list(x)
            n[a] += step
            y = orbit(n)
            if sum(y)==1:
                degree += weight
                continue
            degree += 1
            if y[0]==r:
                rhs[i] += 1
            else:
                row.append(i)
                col.append(index[y])
                values.append(-1)
        row.append(i)
        col.append(i)
        values.append(degree)
    mat = coo_matrix((values,(row,col)), shape=(len(states),len(states))).tocsr()
    h = spsolve(mat,rhs)
    assert np.max(np.abs(mat@h-rhs)) < 1e-10
    a,b = h[index[(2,)+(0,)*(d-1)]], h[index[(1,1)+(0,)*(d-2)]]
    return (a,b), d*weight*(a+(2*d-2)*b)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--radii',type=int,nargs='*',default=[3,4,6,8,12,20,32])
    args=ap.parse_args()
    print('d\tclock_two_neighbors\tradius\taxial_escape\tbent_escape\trate')
    for d in (3,4,5):
        for h in (1,1.5,2):
            weight = 2*h/(h+2)
            for r in (args.radii if d==3 else [])+[None]:
                esc,rate = infinite(d,weight) if r is None else cube(d,r,weight)
                if r is None and h==2:
                    assert abs(rate-d/(green((0,)*d)-1)) < 1e-9
                print(d,h,r or 'inf',*(f'{x:.10f}' for x in (*esc,rate)),sep='\t')
