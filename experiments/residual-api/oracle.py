"""Seven input templates and one row-marker projection, in little-endian FP32."""
import hashlib
import math
from pathlib import Path
import struct
import sys

data = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(data).hexdigest() != '3bef09f2a353ca51a575a717083c317ed2e7565e8cf2a321c4806637d571b816':
    raise ValueError('not the pinned layer 0 expert 0 fixture')
m, g = struct.unpack_from('<II', data)
k = g*32
codes = memoryview(data)[8:8+m*g*16]
scales = data[8+m*g*16:]
hot = [0, 1, 31, 32, k-1]
dense = [(i*7+3) % 17 - 8 for i in range(k)]
other = [(1+i%8) * (-1 if i%11 < 6 else 1) for i in range(k)]


def twice(n):
    sign = -1 if n & 8 else 1
    e, f = divmod(n & 7, 2)
    return sign * (f if e == 0 else (2 + f) << (e-1))


pairs = [(twice(b % 16), twice(b // 16)) for b in range(256)]
result = bytearray(m*8*4)
eligible = exact = 0
for row in range(m):
    e = scales[row*g:(row+1)*g]
    base = min(e)
    w = [v << (e[i//16]-base) for i, b in enumerate(codes[row*k//2:(row+1)*k//2]) for v in pairs[b]]
    eligible += max(e)-base <= 3
    # Bounding the absolute sum bounds every possible partial sum for these inputs.
    bound = 8 * sum(abs(v)*8 for v in w) + (511//7)*abs(w[k//2])
    exact += bound <= 2**24
    dots = [sum(v*x for v, x in zip(w, pattern)) for pattern in (dense, other)]
    for t, integer in enumerate([*(w[j] for j in hot), *dots, w[k//2]]):
        struct.pack_into('<f', result, 4*(t*m+row), math.ldexp(integer, base-128))
if exact != m or min(scales) < 32 or max(scales) > 200:
    raise ValueError('fixture no longer satisfies the exact normal-arithmetic control')
Path(sys.argv[2]).write_bytes(result)
print(f'{m} rows, scale bytes {min(scales)}..{max(scales)}, {eligible} with spread <= 3, {exact} with exact dense test sums')
