"""Independent scalar check of manual E4M3 RNE arithmetic; no CUDA/imported packages."""
import struct,json
from pathlib import Path

def bits(x):return struct.unpack('<I',struct.pack('<f',x))[0]
def f32bits(b):return struct.unpack('<f',struct.pack('<I',b))[0]
def val(c):
 e,m=divmod(c,8)
 return m*2**-9 if e==0 else (1+m/8)*2**(e-7)
def encode(x):
 b=bits(x);rounded=b+0x7ffff+((b>>20)&1)
 normal=(((rounded>>23)-120)<<3)|((rounded>>20)&7)
 sub=x*512;lower=int(sub//1);d=sub-lower
 subnormal=lower+int(d>.5 or d==.5 and lower%2==1)
 return min(subnormal if x<.015625 else normal,126)
vals=[val(c) for c in range(127)];fixtures=vals[:]
for lo,hi in zip(vals,vals[1:]):
 mid=(lo+hi)/2;b=bits(mid);fixtures.extend([f32bits(b-1),mid,f32bits(b+1)])
fail=[]
for x in fixtures:
 expected=min(range(127),key=lambda c:(abs(x-vals[c]),c%2,c))
 got=encode(x)
 if got!=expected:fail.append({'x':x,'got':got,'expected':expected})
report={'passed':not fail,'test':'E4M3 scalar encoder all finite codes and neighboring midpoint ULPs','fixtures':len(fixtures),'failures':fail}
Path('codec-cpu-check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
assert not fail
