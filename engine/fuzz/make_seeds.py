"""Build a seed corpus from a real GGUF: a small valid file that keeps the
real header's scalar keys, short versions of its arrays and a few tensor
infos with tiny data, plus truncations of it. Usage: make_seeds.py in.gguf outdir"""
import struct, sys, os

src, out = sys.argv[1], sys.argv[2]
f = open(src, 'rb'); buf = f.read(16 << 20)
pos = 0
def rd(fmt):
    global pos
    v = struct.unpack_from('<' + fmt, buf, pos); pos += struct.calcsize(fmt); return v[0]
def rstr():
    global pos
    n = rd('Q'); s = buf[pos:pos + n]; pos += n; return s
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
FMT = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'B',10:'Q',11:'q',12:'d'}
def rval(t):
    if t == 8: return rstr()
    if t == 9:
        et = rd('I'); n = rd('Q')
        return (et, [rval(et) for _ in range(n)])
    return rd(FMT[t])
def wstr(s): return struct.pack('<Q', len(s)) + s
def wval(t, v):
    if t == 8: return wstr(v)
    if t == 9:
        et, items = v; items = items[:5]
        return struct.pack('<IQ', et, len(items)) + b''.join(wval(et, x) for x in items)
    return struct.pack('<' + FMT[t], v)

assert buf[:4] == b'GGUF'; pos = 4
ver = rd('I'); nt = rd('Q'); nkv = rd('Q')
kvs = []
for _ in range(nkv):
    k = rstr(); t = rd('I'); v = rval(t)
    if k != b'tokenizer.chat_template': kvs.append((k, t, v))
BLOCK = {0:(1,4),1:(1,2),8:(32,34),12:(256,144),13:(256,176),14:(256,210),6:(32,22)}
tensors = []
for _ in range(nt):
    name = rstr(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; ty = rd('I'); off = rd('Q')
    tensors.append((name, ty, dims))
# keep a few tensors, shrink them to one block row
keep = []
seen = set()
for name, ty, dims in tensors:
    if ty in BLOCK and ty not in seen:
        seen.add(ty); bs, bb = BLOCK[ty]; keep.append((name, ty, [bs] + ([2] if len(dims) > 1 else [])))
body = b''
off = 0
infos = b''
for name, ty, dims in keep:
    bs, bb = BLOCK[ty]; n = 1
    for d in dims: n *= d
    size = n // bs * bb
    infos += wstr(name) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', ty, off)
    off += (size + 31) // 32 * 32
hdr = b'GGUF' + struct.pack('<IQQ', ver, len(keep), len(kvs))
hdr += b''.join(wstr(k) + struct.pack('<I', t) + wval(t, v) for k, t, v in kvs)
hdr += infos
hdr += b'\0' * ((32 - len(hdr) % 32) % 32)
data = bytes((i * 37) & 0xff for i in range(off))
mini = hdr + data
os.makedirs(out, exist_ok=True)
open(os.path.join(out, 'mini-valid.gguf'), 'wb').write(mini)
for n in [4, 8, 16, 24, 64, 256, 1024, len(hdr) - 1, len(hdr), len(mini) - 1]:
    open(os.path.join(out, f'trunc-{n}.gguf'), 'wb').write(mini[:n])
open(os.path.join(out, 'real-head-4k.gguf'), 'wb').write(buf[:4096])
print('mini', len(mini), 'tensors', [k[0] for k in keep])
