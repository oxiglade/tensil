"""Extract expert 0 of the pinned gpt-oss-20b layer 0 mlp1 projection."""
import hashlib
import json
from pathlib import Path
import struct
import sys
from urllib.request import Request, urlopen

URL = 'https://huggingface.co/openai/gpt-oss-20b/resolve/6cee5e81ee83917806bbde320786a8fb61efebee/original/model.safetensors'


def read_range(start, size):
    end = start + size - 1
    req = Request(f'{URL}?range={start}-{end}', headers={'Range': f'bytes={start}-{end}'})
    with urlopen(req, timeout=90) as response:
        if response.status != 206 or not response.headers['Content-Range'].startswith(f'bytes {start}-{end}/'):
            raise ValueError('server did not return the requested checkpoint range')
        data = response.read(size + 1)
    if len(data) != size:
        raise ValueError('truncated checkpoint range')
    return data


if __name__ == '__main__':
    size, = struct.unpack('<Q', read_range(0, 8))
    header = json.loads(read_range(8, size))
    codes, scales = [header[f'block.0.mlp.mlp1_weight.{key}'] for key in ('blocks', 'scales')]
    experts, outputs, groups, packing = codes['shape']
    assert packing == 16 and scales['shape'] == [experts, outputs, groups]
    payload = bytearray(struct.pack('<II', outputs, groups))
    for spec, length in [(codes, outputs*groups*16), (scales, outputs*groups)]:
        start, end = spec['data_offsets']
        assert spec['dtype'] == 'U8' and end-start == experts*length
        payload.extend(read_range(8 + size + start, length))
    Path(sys.argv[1]).write_bytes(payload)
    print(f'{groups*32} -> {outputs}, {len(payload)} bytes, sha256={hashlib.sha256(payload).hexdigest()}')
