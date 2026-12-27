"""Scalar oracle for the 2x2 transfer, plus edge cases for the support constraint."""
import json
import math
from fractions import Fraction

import numpy as np
import torch

from p1_write import audit, compete


def reference(x, offset, integer):
    y = x.copy()
    for i in range(len(y)):
        for t in range(2, 8):
            for r in range(0, 14, 2):
                for c in range(0, 14, 2):
                    for channels, opposite in [(range(5), range(5, 7)), (range(5, 7), range(5))]:
                        def means(group, dr, dc):
                            vals = [sum(x[i,t,k,(a-dr)%14,(b-dc)%14] for k in group)
                                    for a in [r,r+1] for b in [c,c+1]]
                            if integer:
                                return np.array([Fraction(int(v), 16*len(group)) for v in vals])
                            return np.array(vals)/(16*len(group))
                        own, other = means(channels, 0, 0), means(opposite, *offset)
                        h = abs((own-own.mean())-(other-other.mean()))
                        d, u = int(h.argmin()), int(h.argmax())
                        span = h[u]-h[d]
                        for k in channels:
                            down = (i,t,k,r+d//2,c+d%2)
                            up = (i,t,k,r+u//2,c+u%2)
                            mass = min(span/(span+1/16), max(x[down]-1, 0), 16-x[up], x[up])
                            if integer:
                                mass = math.floor(mass+.5)
                            y[down] -= mass
                            y[up] += mass
    return y


def run():
    rng = np.random.default_rng(20261226)
    tests = {}
    for integer in (True, False):
        q = rng.uniform(0, 16, (2,8,7,14,14))
        if integer:
            q = q.round()
        q[:, 0] = q[:, 1, [4, 6]] = 0
        # First clip with contiguous flat block; caps and zeros are exercised by random counts.
        q[0, 2:, :, :4, :4] = 8
        x = torch.from_numpy(q)
        for offset in ((0, 0), (6, 6)):
            y = compete(x, offset, integer)
            metrics = audit(x, y, integer)
            expected = reference(q, offset, integer)
            if not np.allclose(expected, y.numpy(), rtol=0, atol=1e-12):
                raise ValueError(('scalar mismatch', integer, offset, np.max(abs(y.numpy()-expected))))
            # Disturb the second clip and all later steps; earlier outputs cannot depend on them.
            altered = x.clone()
            altered[1] = 0
            altered[0, 6:] = 0
            if not torch.equal(compete(altered, offset, integer)[0, :6], y[0, :6]):
                raise ValueError('look-ahead / batch dependence')
            if not metrics['moved'].sum() or not torch.equal(x, compete(x, None, integer)):
                raise ValueError('degenerate output')
            tests[str((integer, offset))] = float(np.abs(y.numpy()-expected).max())
    neutral = torch.full((1,8,7,14,14),8.,dtype=torch.float64)
    neutral[:,0] = neutral[:,1,[4,6]] = 0
    for offset in (None, (0,0), (6,6)):
        y = compete(neutral, offset, True)
        if not torch.equal(y, neutral) or audit(neutral,y,True)['delta_units'].sum():
            raise ValueError('constant map or first messages')
    return dict(max_errors=tests, no_lookahead=True, flat_prefix=True)


if __name__ == '__main__':
    print(json.dumps(run()))
