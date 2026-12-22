"""Derive the control and paged attention from the checked-out Inkling kernel."""
from pathlib import Path
src=Path('../../src/models/inkling-2-mini/inkling.hip').read_text()
def function(begin):
    a=src.index(begin)
    return src[a:src.index('\n}',a)+2]+'\n'
steps=Path('../../src/core/dgraph.h').read_text()
s=next(line for line in steps.splitlines() if line.startswith('struct DStepSlot {'))
q8=function('struct Q8B {')
k=function('template <bool SP, int KQ, bool DecodeQ8 = false, bool FullQ8 = false>\n__global__ void __launch_bounds__(256) k_attn(')
def one(a,b):
    global m
    assert m.count(a)==1,a
    m=m.replace(a,b)
m=k
one('k_attn(', 'mapped_attn(')
one('int dlo, int slo) {','''int dlo, int slo,
        const resident::Page * __restrict__ tables) {
    static_assert(FullQ8 && DecodeQ8 && SP && KQ==1);
    const auto * table=tables+bs[blockIdx.y].kv*(R/resident::Layout::rows);''')
one('kc += bs[tok].kv * kvs; vc += bs[tok].kv * kvs; ','')
one('const int r = base + kp * D;', '''const auto off=resident::Layout::lookup(table,0,hk,kp);
            const size_t r=off.code + part*DL;''')
one('return Line{p[0], p[1], sc[r >> 5]};','return Line{p[0],p[1],((const __half *)(buf + off.scale))[part]};')
# FullQ8 never uses the legacy scale base. Avoid computing a pointer past a short arena.
one('kq8 + (int64_t) HK * R * D','kq8')
one('vq8 + (int64_t) HK * R * D','vq8')
Path('derived.inc').write_text(s+'\n'+q8+k+m)
