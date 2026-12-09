"""Rigorous d=3 Green integrals and split-rate enclosures using python-flint."""
from fractions import Fraction
from itertools import permutations, product
from math import factorial
from flint import arb, ctx

ctx.prec = 256
degree = 90
last_power = 100
d = 3


def orbit(x):
    return tuple(sorted(map(abs, x), reverse=True))


def displacements(x):
    return {tuple(i*s for i,s in zip(y, signs)) for y in permutations(x)
            for signs in product((-1,1), repeat=d)}


def difference(x,y):
    return orbit(tuple(i-j for i,j in zip(x,y)))


e = (1,0,0)
reps = [(2,0,0), (1,1,0)]
shells = [displacements(r) for r in reps]
offsets = {e,(0,0,0),*reps}
for shell in shells:
    offsets.update(difference(x,y) for x in [e,*reps] for y in shell)

nodes = [arb.legendre_p_root(degree,i,weight=True) for i in range(degree)]
g = {x:arb(0) for x in sorted(offsets)}
for k in range(-1,last_power):
    lo,hi = (0,1) if k==-1 else (2**k,2**(k+1))
    width = arb(hi-lo)/2
    for node, weight in nodes:
        t = lo + width*(1+node)
        bessel = [t.bessel_i(i,scaled=True) for i in range(5)]
        coeff = d*width*weight
        for x in g:
            g[x] += coeff*bessel[x[0]]*bessel[x[1]]*bessel[x[2]]

# Bounds for the quadrature error on [0,1] and the union of dyadic panels.
n = 2*degree
small = Fraction(2*d*d**n, factorial(n))
dyadic = Fraction(2*d*(2**last_power-1), 2**n)
tail = 2*d*(arb.pi()/8)**(arb(3)/2)/2**(last_power//2)
error = arb(small.numerator)/small.denominator+arb(dyadic.numerator)/dyadic.denominator
for x in g:
    g[x] += arb(0,error+tail)
print('d=3, 90 Gauss nodes/panel, tail starts at 2^100, 256-bit Arb')
print('Green(0)',g[(0,0,0)])
hit = [g[x]/g[e] for x in reps]
killed = [[arb(0) for j in reps] for i in reps]
for j,shell in enumerate(shells):
    boundary = sum(g[difference(e,y)] for y in shell)
    for i,x in enumerate(reps):
        killed[i][j] = (j+1)*(sum(g[difference(x,y)] for y in shell)-hit[i]*boundary)/(2*d)
for h in [1,2]:
    theta = arb(2*h)/(h+2)
    a,b = 1-(1-theta)*killed[0][0], -(1-theta)*killed[0][1]
    c,f = -(1-theta)*killed[1][0], 1-(1-theta)*killed[1][1]
    u,v = 1-hit[0],1-hit[1]
    det = a*f-b*c
    assert det>0
    axial,bent = (f*u-b*v)/det,(a*v-c*u)/det
    result = d*theta*(axial+(2*d-2)*bent)
    if h==2:
        assert result.overlaps(d/(g[(0,0,0)]-1))
    print('h',h,'theta',theta,'escape_axial',axial,'escape_bent',bent,'rate',result)
    endpoints = ('4.8546699432','4.8546699434') if h==1 else ('5.8096068761','5.8096068763')
    assert arb(endpoints[0]) < result < arb(endpoints[1])
