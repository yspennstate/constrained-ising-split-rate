"""Rebuild the pair dynamics from site flips using rational arithmetic."""
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import combinations_with_replacement


def neighbors(x):
    for i in range(len(x)):
        for s in (-1,1):
            y=list(x)
            y[i]+=s
            yield tuple(y)


def orbit(x):
    return tuple(sorted(map(abs,x),reverse=True))


def shape(s):
    if len(s)==1:
        return 'one'
    x,y=s
    return orbit([a-b for a,b in zip(x,y)])


def activity(s,h):
    counts=Counter(y for x in s for y in neighbors(x))
    return {y:1+(h-1)*(k-1) for y,k in counts.items()}


@cache
def relax(s,h):
    # A pure death chain terminates when its occupants have no occupied neighbor.
    rates=activity(s,h)
    total=sum(rates.get(x,0) for x in s)
    if not total:
        return {shape(s):Q(1)}
    law=Counter()
    for x in s:
        if x in rates:
            for y,prob in relax(s-{x},h).items():
                law[y]+=Q(rates[x],total)*prob
    return law


def activate_pair(x,h):
    s=frozenset([tuple(0 for _ in x),x])
    flux=Counter()
    for y,rate in activity(s,h).items():
        for z,prob in relax(s|{y},h).items():
            flux[z]+=rate*prob
    flux.pop(x,None)
    return flux


def gauss(a,b):
    n=len(b)
    for i in range(n):
        piv=a[i][i]
        assert piv
        for j in range(i+1,n):
            if a[j][i]:
                mult=a[j][i]/piv
                a[j]=[v-mult*w for v,w in zip(a[j],a[i])]
                b[j]-=mult*b[i]
    out=[Q(0)]*n
    for i in reversed(range(n)):
        out[i]=(b[i]-sum(a[i][j]*out[j] for j in range(i+1,n)))/a[i][i]
    return out


def check(d,r,h):
    theta=Q(2*h,h+2)
    states=[tuple(reversed(x)) for x in combinations_with_replacement(range(r),d) if sum(x)>=2]
    indices={x:i for i,x in enumerate(states)}
    a=[[Q(0) for x in states] for y in states]
    b=[Q(0) for x in states]
    for i,x in enumerate(states):
        micro=activate_pair(x,h)
        predicted=Counter()
        for y in neighbors(x):
            if sum(map(abs,y))==1:
                predicted['one']+=theta
            else:
                predicted[orbit(y)]+=1
        predicted.pop(x,None)
        assert micro==predicted,(x,h,micro,predicted)
        for y,rate in micro.items():
            a[i][i]+=rate
            if y=='one':
                continue
            if y[0]==r:
                b[i]+=rate
            else:
                a[i][indices[y]]-=rate
    escape=gauss(a,b)
    # Directly enumerate two births from a singleton and all subsequent deaths.
    org=(0,)*d
    effective=Q(0)
    for x in neighbors(org):
        pair=frozenset([org,x])
        for y,rate in activity(pair,h).items():
            if y in pair:
                continue
            for z,prob in relax(pair|{y},h).items():
                if z!='one':
                    effective+=Q(rate,2)*prob*escape[indices[z]]
    axial=escape[indices[(2,)+(0,)*(d-1)]]
    bent=escape[indices[(1,1)+(0,)*(d-2)]]
    assert effective==d*theta*(axial+(2*d-2)*bent)
    return len(states),effective


if __name__=='__main__':
    print('d\tradius\th\torbits\texact_rate\tdecimal')
    for d,r in [(2,3),(2,4),(3,3),(3,4),(4,3)]:
        for h in [Q(1),Q(3,2),Q(2)]:
            count,rate=check(d,r,h)
            print(d,r,h,count,rate,f'{float(rate):.10f}',sep='\t')
