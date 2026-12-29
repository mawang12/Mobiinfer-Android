from pathlib import Path
from ctypes import CDLL, create_string_buffer, c_void_p, c_int, c_size_t
import hashlib, json, zlib
from gguf import GGUFReader, GGMLQuantizationType

f=Path('out/assets/fixture')
unpack=CDLL('out/unpack.so').unpack_fixture
unpack.argtypes=[c_void_p,c_void_p,c_int,c_int,c_size_t]
unpack.restype=c_int
def read(file):
    return {t.name:t.data.tobytes() for t in GGUFReader(f/file).tensors}
full,base=read('test.gguf'),read('resident.gguf')
tiled=f/'tiled'
m=json.loads((tiled/'manifest.json').read_text())
ex={e['tensor_name'] for e in m['entries']}
assert m['backend_layout']=='hexagon-tiled-v1' and len(ex)==12
assert set(full)==set(base)|ex and not set(base)&ex
assert all(base[n]==full[n] for n in base)
print('GGUF verified: %d unchanged resident tensors, %d removed expert tensors'%(len(base),len(ex)))
conv=m['hexagon_conversion']
ncrc=nmat=0
for name,index in conv['expert_checksums'].items():
    data=(tiled/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==conv['files_sha256'][name]
    stride=index['stride']
    assert len(data)==stride*8 and len(index['crc32'])==8
    for i,crc in enumerate(index['crc32']):
        start=i*stride
        assert zlib.crc32(data[start:start+stride])==crc
        ncrc+=1
        for entry in m['entries']:
            if entry['repacked_file']!=name: continue
            size=entry['bytes_per_expert']
            pos=start+entry['repacked_offset']
            buf=create_string_buffer(size)
            dtype=GGMLQuantizationType[entry['quant_type']].value
            assert unpack(buf,data[pos:pos+size],dtype,entry['shape'][1],size)==1
            assert buf.raw==full[entry['tensor_name']][i*size:(i+1)*size]
            nmat+=1
assert ncrc==48 and nmat==96
print('6 shard SHA256s, 48 expert CRC32s, 96 unpacked matrices match original GGUF bytes')
