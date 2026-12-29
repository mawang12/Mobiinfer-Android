import sys, json, zlib, shutil
from pathlib import Path
from gguf import GGUFReader, GGMLQuantizationType
work=Path(sys.argv[1])
out=Path('out/assets/loop48')
m=json.loads((work/'tiled/manifest.json').read_text())
full={t.name:t for t in GGUFReader(work/'full.gguf').tensors}
res={t.name:t for t in GGUFReader(work/'resident.gguf').tensors}
assert (set(full)-set(res))=={e['tensor_name'] for e in m['entries']}
assert all(full[n].data.tobytes()==t.data.tobytes() for n,t in res.items())
m['source']={'model_files':['full.gguf']}
plan=[]
for layer in range(24):
    entries=sorted([e for e in m['entries'] if e['layer']==layer],key=lambda e:e['repacked_offset'])
    assert len(entries)==2
    name=f'layer_{layer:03}.bin'
    for e,rows,offset in zip(entries,[64,128],[0,2304]):
        e['source_shard']='full.gguf'
        t=full[e['tensor_name']]
        assert e['shape']==[64,rows,128] and e['repacked_offset']==offset and e['expert_stride']==6912
        assert e['repacked_file']==name and e['source_offset']==t.data_offset
        assert int(t.tensor_type)==int(GGMLQuantizationType[e['quant_type']])
        plan.append(f'{int(t.tensor_type)} {int(t.data_offset)}')
    checks=m['hexagon_conversion']['expert_checksums'][name]
    data=(work/'tiled'/name).read_bytes()
    assert len(data)==6912*128 and checks['stride']==6912
    assert checks['crc32']==[zlib.crc32(data[i*6912:(i+1)*6912]) for i in range(128)]
    plan.append(str(zlib.crc32(data)))
(out/'tiled/manifest.json').write_text(json.dumps(m,indent=2)+'\n')
(out/'plan.txt').write_text('\n'.join(plan)+'\n')
for name in ['full.gguf','resident.gguf']:
    shutil.copyfile(work/name,out/name)
print(len(full),len(res),'validated. 24 shards, 3072 experts.')
