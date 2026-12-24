"""Reproduce the delay diagnostics from the 36 archived observations. H. Hamam."""
import csv
import math
from pathlib import Path

def kernel(r):
    return (2*math.sqrt(1-r*r)*math.acos(r)-math.pi*(1-r))/(4*(1+r))

def main():
    rows = {}
    with (Path(__file__).parent/'results/delay_profile.csv').open() as f:
        for row in csv.DictReader(f):
            rate, delay, r, q, se, theory, ref = (float(x or 'nan') for x in row.values())
            rows.setdefault((rate, delay), {})[r] = (q, se, theory, ref)
    assert len(rows) == 6
    residuals = []
    for (rate, delay), data in sorted(rows.items()):
        assert len(data) == 6 and len({v[3] for v in data.values()}) == 1
        if delay == 0:
            residuals.extend((v[0]-v[2])/v[1] for v in data.values())
            continue
        a, b = data[.1], data[.8]
        tilt_ratio = (b[0]/kernel(.8))/(a[0]/kernel(.1))
        # Positive covariance due to the common reference reduces ratio variance.
        bound = tilt_ratio * math.hypot(a[1]/a[0], b[1]/b[0])
        g = data[.36][0]/kernel(.36)
        denom = 1-(math.pi/4-.5)*g
        apparent = f'{g/denom-1:.4f}' if denom > 0 else 'outside model'
        print(f'rate={rate:g} delay={delay:g} tilt={100*(tilt_ratio-1):.2f}% '
              f'first-order SE upper bound={math.ceil(10000*bound)/100:.2f} pp apparent rate={apparent}')
    assert len(residuals) == 18
    print('Descriptive residual sum of squares:', sum(x*x for x in residuals))
    print('Maximum absolute standardized residual:', max(map(abs,residuals)))

if __name__ == '__main__':
    main()
