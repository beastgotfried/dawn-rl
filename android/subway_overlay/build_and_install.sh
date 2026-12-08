#!/usr/bin/env bash
set -euo pipefail

SDK="/opt/homebrew/share/android-commandlinetools"
BT="$SDK/build-tools/36.0.0"
AJAR="$SDK/platforms/android-34/android.jar"
ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD="/tmp/dawnrl-overlay-build"
SERIAL="${1:-emulator-5554}"

rm -rf "$BUILD"
mkdir -p "$BUILD/classes" "$BUILD/dex"

# 1. Compile Java sources
javac --release 11 -classpath "$AJAR" -d "$BUILD/classes" \
  "$ROOT/src/com/dawnrl/overlay/LaunchActivity.java" \
  "$ROOT/src/com/dawnrl/overlay/OverlayService.java"

# 2. Convert bytecode to DEX
"$BT/d8" --lib "$AJAR" --output "$BUILD/dex" \
  "$BUILD/classes/com/dawnrl/overlay/"*.class

# 3. Package minimal APK with aapt2
"$BT/aapt2" link \
  -o "$BUILD/unsigned.apk" \
  -I "$AJAR" \
  --manifest "$ROOT/AndroidManifest.xml" \
  --min-sdk-version 26 \
  --target-sdk-version 34

(cd "$BUILD/dex" && zip -qj "$BUILD/unsigned.apk" classes.dex)

# 4. Zipalign + sign with a local debug keystore
"$BT/zipalign" -f 4 "$BUILD/unsigned.apk" "$BUILD/aligned.apk"
KS="$HOME/.android/debug.keystore"
if [ ! -f "$KS" ]; then
  mkdir -p "$HOME/.android"
  keytool -genkeypair -v -keystore "$KS" -storepass android -alias androiddebugkey \
    -keypass android -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
fi
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android \
  --out "$BUILD/dawnrl-overlay.apk" "$BUILD/aligned.apk"

if [ "${NO_INSTALL:-0}" = "1" ]; then
  echo "OVERLAY_BUILT $BUILD/dawnrl-overlay.apk (not installed)"
  exit 0
fi

# 5. Install on emulator, grant overlay permission, forward TCP 18555, start service.
# The service is started directly, so the game keeps the foreground.
adb -s "$SERIAL" install -r "$BUILD/dawnrl-overlay.apk"
adb -s "$SERIAL" shell appops set com.dawnrl.overlay SYSTEM_ALERT_WINDOW allow
adb -s "$SERIAL" forward tcp:18555 tcp:18555
adb -s "$SERIAL" shell am start-foreground-service -n com.dawnrl.overlay/.OverlayService
echo "OVERLAY_READY on $SERIAL (tcp:18555)"
