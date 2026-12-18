from pathlib import Path
import json
import random

ROOT = Path(__file__).parent
MAX = 2**31 - 1

def network(left, length, compare):
    def merge(left, length, step):
        double = step * 2
        if double < length:
            merge(left, length, double)
            merge(left + step, length, double)
            for i in range(left + step, left + length - step, double):
                compare(i, i + step)
        else:
            compare(left, left + step)
    if length > 1:
        half = length // 2
        network(left, half, compare)
        network(left + half, half, compare)
        merge(left, length, 1)

def sort_model(values, p):
    if not values:
        return []
    b = 1
    while b < (len(values) + p - 1) // p:
        b *= 2
    padded = values + [MAX] * (b * p - len(values))
    blocks = [padded[i*b:(i+1)*b] for i in range(p)]
    for block in blocks:
        def cs(i,j):
            if block[i] > block[j]:
                block[i], block[j] = block[j], block[i]
        network(0,b,cs)
    q = 1
    while q < p:
        q *= 2
    def cb(i,j):
        if i >= p or j >= p:
            return
        a, c = blocks[i], blocks[j]
        # Same two-ended merge selections as compareBlocks in supplied C++.
        lo, hi = [], [0]*b
        x = y = 0
        for k in range(b):
            if x >= b:
                lo.append(c[y]); y += 1
            elif y >= b or a[x] <= c[y]:
                lo.append(a[x]); x += 1
            else:
                lo.append(c[y]); y += 1
        x = y = b-1
        for k in range(b-1,-1,-1):
            if x < 0:
                hi[k] = c[y]; y -= 1
            elif y < 0 or a[x] >= c[y]:
                hi[k] = a[x]; x -= 1
            else:
                hi[k] = c[y]; y -= 1
        blocks[i], blocks[j] = lo, hi
    network(0,q,cb)
    return sum(blocks,[])[:len(values)]

rng = random.Random(20261125)
counts = {k:0 for k in ['Случайные','По возрастанию','По убыванию','Одинаковые','Повторы и отрицательные','Границы int']}
for n in range(1,66):
    cases = {
        'Случайные':[rng.randint(-10000,10000) for _ in range(n)],
        'По возрастанию':list(range(n)),
        'По убыванию':list(range(n-1,-1,-1)),
        'Одинаковые':[7]*n,
        'Повторы и отрицательные':[rng.randint(-3,3) for _ in range(n)],
        'Границы int':[[-2**31,MAX,0,-1,1][i%5] for i in range(n)]
    }
    for p in range(1,9):
        for label, values in cases.items():
            actual=sort_model(values,p)
            assert actual == sorted(values), (n,p,label,values,actual)
            counts[label] += 1
example=[9,-3,7,1,8,2,2,-1,6,0,5,4,3,-2,10,1]
report={'method':'Behavioral Python model of supplied C++ arithmetic and comparator schedule, no MPI runtime execution',
        'n_range':[1,65],'p_range':[1,8],'counts':counts,'total':sum(counts.values()),
        'example_input':example,'example_output':sort_model(example,4)}
(ROOT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
