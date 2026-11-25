"""Summarize run.sh output separately for the ascending and descending sweeps."""
import csv
from collections import defaultdict
from statistics import median
import sys

rows = defaultdict(dict)
sweep = 0
mlx_sweep = 0
for line in sys.stdin:
    fields = line.strip().split(',')
    if line.startswith('device='):
        sweep += 1
    elif fields[0] == 'sample':
        _, n, path, rep, wall, gpu = fields
        rows[sweep, int(n), path][int(rep)] = (float(wall), float(gpu))
    elif fields[0] == 'mlx_sweep':
        mlx_sweep = int(fields[1])
    elif fields[0] in ('mlx_sample','mlx_packed_sample'):
        _, n, rep, wall = fields
        path = 'mlx_dense' if fields[0] == 'mlx_sample' else 'mlx_packed'
        rows[mlx_sweep, int(n), path][int(rep)] = (float(wall),)

writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['sweep','rows','path','first_wall_ms','wall_p50_ms','first_gpu_ms','gpu_p50_ms'])
for (sweep,n,path), samples in sorted(rows.items()):
    if set(samples) != set(range(13)):
        raise ValueError(f'incomplete samples: {sweep} {n} {path}')
    times = []
    for i in range(len(samples[0])):
        times.extend((samples[0][i], median(samples[r][i] for r in range(3,13))))
    writer.writerow([sweep,n,path,*[f'{t:.6f}' for t in times],*(['',''] if len(times)==2 else [])])
