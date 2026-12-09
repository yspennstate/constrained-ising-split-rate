"""Rigorous enclosures of kappa (h=1, h=2) on Z^3 by validated integration.

Independent of certify.py.  Every lattice Green function value is written as
    G(x) = 3 * int_0^infty prod_i e^{-t} I_{x_i}(t) dt
(discrete-time simple random walk on Z^3, G(0) = expected number of visits to 0).
The integral over [0, T] is computed with Arb's validated integrator
(acb.integral; F. Johansson, ICMS 2018, LNCS 10931, 255-263), which returns
certified enclosures for integrands holomorphic near the path (here the
integrand is entire); the tail over [T, infty) is enclosed using
    0 <= e^{-t} I_a(t) <= e^{-t} I_0(t) <= (pi/8)^{1/2} t^{-1/2},
which follows from I_a(t) = (1/pi) int_0^pi e^{t cos f} cos(a f) df and
1 - cos f >= 2 f^2 / pi^2 on [0, pi].  Hence the tail lies in
[0, 2*3*(pi/8)^{3/2} T^{-1/2}].

The escape probabilities H(2e1), H(e1+e2) of the theta-walk solve the 2x2
system of Proposition 2.3 of the paper; kappa = 3 theta [H(2e1) + 4 H(e1+e2)].
For h = 2 the result is compared with 3/(G(0)-1) (Proposition 2.4), where
G(0) is evaluated from the Gamma-function form of Watson's integral
(Borwein-Zucker, as quoted in Guttmann, J. Phys. A 43 (2010) 305205,
Section 1.1)
    G(0) = (sqrt(3)-1) [Gamma(1/24) Gamma(11/24)]^2 / (32 pi^3),
and, as a cross-check, from the product
    sqrt(6)/(32 pi^3) Gamma(1/24) Gamma(5/24) Gamma(7/24) Gamma(11/24).

Usage: python3 certify_arb.py   (needs python-flint >= 0.6)
"""
from itertools import permutations, product
from flint import arb, acb, ctx

ctx.prec = 128
d = 3
LOGT = 120                     # T = 2^120
T = arb(2) ** LOGT


def orbit(x):
    return tuple(sorted(map(abs, x), reverse=True))


def shell(x):
    return {tuple(a * s for a, s in zip(y, sg))
            for y in permutations(x) for sg in product((-1, 1), repeat=d)}


def diff(x, y):
    return orbit(tuple(a - b for a, b in zip(x, y)))


e = (1, 0, 0)
reps = [(2, 0, 0), (1, 1, 0)]          # axial, bent representatives of S2
nA = [1, 2]                            # number of neighbours in A
shells = [shell(r) for r in reps]
need = {(0, 0, 0), e, *reps}
for sh in shells:
    for x in [e, *reps]:
        for y in sh:
            need.add(diff(x, y))
need = sorted(need)


def green(x):
    a = x

    def f(t, analytic):
        # e^{-3t} I_{a1}(t) I_{a2}(t) I_{a3}(t); principal branches are
        # entire in t for integer order, so no analyticity check is needed.
        v = acb(1)
        for k in a:
            v *= t.bessel_i(k, scaled=True)
        return v
    total = acb(0)
    # dyadic panels [0,1], [1,2], [2,4], ..., [2^(LOGT-1), 2^LOGT]
    edges = [arb(0), arb(1)] + [arb(2) ** k for k in range(1, LOGT + 1)]
    for lo, hi in zip(edges[:-1], edges[1:]):
        total += acb.integral(f, lo, hi, rel_tol=arb(2) ** -100)
    val = 3 * total.real
    assert abs(total.imag) < arb(10) ** -30 or total.imag.contains(0)
    tail = 2 * 3 * (arb.pi() / 8) ** (arb(3) / 2) / arb(2) ** (LOGT // 2)
    return val + arb(0, tail) / 2 + tail / 2   # val + [0, tail]


def main():
    G = {x: green(x) for x in need}
    print('d=3; Arb validated integration on [0,2^%d], tail enclosed; %d bits'
          % (LOGT, ctx.prec))
    for x in [(0, 0, 0), e, (2, 0, 0), (1, 1, 0)]:
        print('G%s = %s' % (x, G[x].str(15, radius=True)))
    watson = ((arb(3).sqrt() - 1)
              * ((arb(1) / 24).gamma() * (arb(11) / 24).gamma()) ** 2
              / (32 * arb.pi() ** 3))
    product = (arb(6).sqrt() / (32 * arb.pi() ** 3)
               * (arb(1) / 24).gamma() * (arb(5) / 24).gamma()
               * (arb(7) / 24).gamma() * (arb(11) / 24).gamma())
    print('Watson G(0) =', watson.str(20, radius=True))
    print('product form =', product.str(20, radius=True))
    assert watson.overlaps(product)
    assert G[(0, 0, 0)].overlaps(watson)
    # exact identity G(e1) = G(0) - 1
    assert (G[e] - G[(0, 0, 0)] + 1).contains(0) or \
        abs(G[e] - G[(0, 0, 0)] + 1) < arb(10) ** -11
    hit = [G[x] / G[e] for x in reps]
    M = [[None, None], [None, None]]
    for j, sh in enumerate(shells):
        base = sum((G[diff(e, y)] for y in sh), arb(0))
        for i, x in enumerate(reps):
            M[i][j] = nA[j] * (sum((G[diff(x, y)] for y in sh), arb(0))
                               - hit[i] * base) / (2 * d)
    out = {}
    for h in (1, 2):
        th = arb(2 * h) / (h + 2)
        a, b = 1 - (1 - th) * M[0][0], -(1 - th) * M[0][1]
        c, f = -(1 - th) * M[1][0], 1 - (1 - th) * M[1][1]
        u, v = 1 - hit[0], 1 - hit[1]
        det = a * f - b * c
        assert det > 0
        Hax, Hbe = (f * u - b * v) / det, (a * v - c * u) / det
        kappa = d * th * (Hax + (2 * d - 2) * Hbe)
        out[h] = kappa
        print('h=%d theta=%s H(2e1)=%s H(e1+e2)=%s kappa=%s'
              % (h, th.str(6), Hax.str(14, radius=True),
                 Hbe.str(14, radius=True), kappa.str(14, radius=True)))
    closed = 3 / (watson - 1)
    print('3/(G(0)-1) from Watson =', closed.str(20, radius=True))
    assert out[2].overlaps(closed)
    assert arb('4.8546699432') < out[1] < arb('4.8546699434')
    assert arb('5.8096068761') < out[2] < arb('5.8096068763')
    print('enclosures 4.8546699432 < kappa(h=1) < 4.8546699434 and '
          '5.8096068761 < kappa(h=2) < 5.8096068763 verified')


if __name__ == '__main__':
    main()
