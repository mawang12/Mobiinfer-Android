#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
: "${NDK:?Set NDK or ANDROID_NDK_ROOT to the Android NDK directory}"
: "${SDK:?Set SDK to the directory containing Android packaging tools}"
export SDK
export LD_LIBRARY_PATH="$SDK:${LD_LIBRARY_PATH:-}"
[ -s out/assets/fixture/reference.f32 ] || bash host.sh
[ -s out/assets/fixture/tiled/manifest.json ] && [ -s out/assets/fixture/resident.gguf ] || bash prepare.sh
[ -s out/assets/loop48/plan.txt ] || bash prepare48.sh
bash native.sh
cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" out/assets/
mkdir -p out/assets/licenses
cp -r "$ROOT/licenses/." out/assets/licenses/
mkdir -p out/classes out/dex
java -m jdk.compiler/com.sun.tools.javac.Main -source 8 -target 8 -Xlint:-options -cp "$SDK/android.jar" -d out/classes src/*.java
java -cp "$SDK/d8.jar" com.android.tools.r8.D8 --release --min-api 34 --lib "$SDK/android.jar" --output out/dex out/classes/org/mobiinfer/inklab/*.class
"$SDK/aapt2" compile --dir res -o out/res.zip
"$SDK/aapt2" link -o out/base.apk -I "$SDK/android.jar" --manifest AndroidManifest.xml out/res.zip
(cd out && cp dex/classes.dex . && zip -q -r -X base.apk classes.dex lib assets)
"$SDK/zipalign" -f -P 16 4 out/base.apk out/aligned.apk
if ! [ -e out/test.p12 ]; then
    keytool -genkeypair -storetype PKCS12 -keystore out/test.p12 -alias inkling-test -keyalg RSA -keysize 3072 -validity 3650 \
        -storepass android -keypass android -dname 'CN=Inkling Lab Local Test, O=Local Test Only'
fi
apk=Inkling-Lab-v0.9.apk
java -jar "$SDK/apksigner.jar" sign --ks out/test.p12 --ks-pass pass:android --v4-signing-enabled false --out "$apk" out/aligned.apk
java -jar "$SDK/apksigner.jar" verify --verbose --print-certs "$apk"
"$SDK/zipalign" -c -P 16 4 "$apk"
"$SDK/aapt2" dump badging "$apk"
python3 "$ROOT/scripts/ci/check-apk-packaging.py" "$apk"
sha256sum "$apk" > "$apk.sha256"
