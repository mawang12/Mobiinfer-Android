from pathlib import Path
import os,re,subprocess,zipfile
base=os.environ.get('NDK') or os.environ.get('ANDROID_NDK_ROOT')
if not base: raise SystemExit('Set NDK or ANDROID_NDK_ROOT')
ndk=Path(base)
abi=ndk/'toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/34'
arm64=[p for p in Path('out/lib/arm64-v8a').glob('*.so') if 'htp-v' not in p.name]
symbols=set()
needs=set()
app={p.name for p in arm64}
for p in arm64+[abi/n for n in ['libc.so','libm.so','libdl.so','liblog.so','libz.so']]:
    for l in subprocess.check_output(['readelf','--dyn-syms','-W',p],text=True).splitlines():
        bits=l.split()
        if len(bits)<8 or not bits[0][0].isdigit(): continue
        sym=bits[7].split('@')[0]
        if bits[6]!='UND': symbols.add(sym)
        elif p.name in app and bits[4]!='WEAK': needs.add(sym)
print('ARM64 required symbols',len(needs),'unresolved',sorted(needs-symbols)[:20])
assert not needs-symbols
with zipfile.ZipFile('Inkling-Lab-v0.8.apk') as z:
    assert z.testzip() is None
    for p in Path('out/lib').rglob('*.so'):
        assert z.read(str(p.relative_to('out')))==p.read_bytes()
    for p in Path('out/assets').rglob('*'):
        if p.is_file(): assert z.read(str(p.relative_to('out')))==p.read_bytes()
    d=z.read('classes.dex')
    for m in (b'run',b'read'):
        assert m+b'\0' in d and 'Java_org_mobiinfer_inklab_Engine_'+m.decode() in symbols
    assert b'Lorg/mobiinfer/inklab/Engine;' in d and b'Lorg/mobiinfer/inklab/Main;' in d
    for suffix in (b'NoCache',b'NoFusion',b'NoPin'):
        assert b'Lorg/mobiinfer/inklab/Engine$'+suffix+b';' not in d
    assert not any(p.endswith(('.p12','.jks','.keystore','.pem','.key')) for p in z.namelist())
    print('Verified archive CRCs, JNI names, assets and packaged binaries.')
