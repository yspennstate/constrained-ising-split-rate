"""Compare the Monte Carlo tables with the exponential and Yule predictions.

Reads data/microscopic.tsv and data/population.tsv (written by
microscopic.cpp) and prints, for each row, the observed fractions, the
predicted values, binomial z-scores and the parameter p*R^2 that controls
the error in Theorem 1.2.  Standard library only.

Usage: python3 summarize_simulation.py data/microscopic.tsv data/population.tsv
"""
import csv
import math
import sys


def rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter='\t'))


def z(count, n, prob):
    return (count - n * prob) / math.sqrt(n * prob * (1 - prob))


def main(micro, pop):
    print('First separated split: fraction with p^2 tau_R beyond the '
          'median (pred 1/2) and twice the median (pred 1/4) of Exp(kappa_R)')
    print('h\tp\tR\tpR^2\tfrac>med\tz\tfrac>2med\tz')
    for r in rows(micro):
        n = int(r['trials'])
        a = int(r['survive_predicted_median'])
        b = int(r['survive_predicted_upper_quartile'])
        p, R = float(r['p']), int(r['R'])
        print('%s\t%s\t%d\t%.4f\t%.4f\t%+.1f\t%.4f\t%+.1f'
              % (r['h'], r['p'], R, p * R * R, a / n, z(a, n, .5),
                 b / n, z(b, n, .25)))
    print()
    print('Population at rescaled time log(2)/kappa: Yule prediction '
          '1/2, 1/4, 1/4')
    print('h\tp\tone\tz\ttwo\tz\t>=3\tz')
    for r in rows(pop):
        n = int(r['trials'])
        c = [int(r['singles']), int(r['pairs']), int(r['three_or_more'])]
        pr = [.5, .25, .25]
        print('%s\t%s\t' % (r['h'], r['p'])
              + '\t'.join('%.4f\t%+.1f' % (k / n, z(k, n, q))
                          for k, q in zip(c, pr)))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
