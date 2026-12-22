"""Expand probes at the pinned builder definitions, including calls through function pointers."""
import re
from pathlib import Path

here = Path(__file__).resolve().parent
metal = Path('src/metal')
counts = [0]*5

for path in sorted(metal.glob('*.rs')) + [Path('src/broadcast_binary.rs')]:
    def wrap(match):
        counts[0] += 1
        sig, fn, params, body = match.groups()
        args = [p.split(':')[0].strip() for p in params.split(',') if p.strip()]
        if path.stem == 'broadcast_binary':
            args = ['spec.width', 'spec.br', 'spec.bc', 'spec.op']
        if path.stem in ('conv', 'argsort'):
            args = []
        fmt = ','.join(['{}'] * len(args))
        name = f'{path.stem}::{fn}({fmt})'
        key = f'format!("{name}", {", ".join(args)})' if args else f'"{name}".into()'
        return sig + '''
    let begin_ns = crate::attribution::attr_now();
    let result: Result<CString> = (|| {''' + body + '''
    })();
    let end_ns = crate::attribution::attr_now();
    if let Ok(ref text) = result {
        crate::attribution::record(begin_ns, end_ns, "source", ''' + key + ''', 0,
            text.as_ptr() as usize, text.to_str().unwrap());
    }
    result
}'''
    pattern = r'(?ms)^(pub\(\w+\) fn (\w*source)\(([^)]*)\) -> Result<CString> \{)(.*?)^}'
    data = path.read_text()
    updated = re.sub(pattern, wrap, data)
    if updated != data:
        path.write_text(updated)

for path in [metal/'backend.mm', *sorted(metal.glob('*.inc'))]:
    data = path.read_text()
    for i, (pattern, replacement) in enumerate([
        (r'\[NSString stringWithUTF8String:(\w+(?:\[\w+\])?)\]', r'attrString(\1)'),
        (r'\[device newLibraryWithSource:(.*?)\s+options:(\S+) error:(&?\w+)\]', r'attrLibrary(device, \1, \2, \3)'),
        (r'\[(\w+) newFunctionWithName:((?:[^\[\]\n]|\[\w+\])+)\]', r'attrFunction(\1, \2)'),
        (r'\[device newComputePipelineStateWithFunction:fn error:error\]', r'attrPipeline(device, fn, error)'),
    ], 1):
        data, n = re.subn(pattern, replacement, data, flags=re.S)
        counts[i] += n
    assert not re.search('newLibraryWithSource:|newFunctionWithName:|newComputePipelineStateWithFunction:|stringWithUTF8String:', data), path
    if path.name == 'backend.mm':
        data = data.replace('static std::atomic_uint resources', (here/'native.inc').read_text() + '\nstatic std::atomic_uint resources')
    path.write_text(data)
print('instrumented', counts)
