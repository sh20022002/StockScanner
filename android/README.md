# SmarTraid Android app

A thin native Android wrapper around the SP500 scanner's phone-friendly web
page. The scanner itself (FastAPI + SSE, torch/polars/yfinance,
multiprocessing) does not run on-device — this app just opens
`<your server URL>/m` in a locked-down WebView.

- Package: `com.smartraid.scanner`
- Min SDK 24, target/compile SDK 34
- Plain `android.app.Activity` / `android.webkit.WebView` — no AndroidX, no
  Kotlin, minimal dependencies.

## First run

1. Install the app and open it.
2. Enter your server's address, e.g. `http://192.168.1.50:8000` (no
   trailing `/m` — the app appends that itself).
3. Tap **Save & Connect**. The address is remembered (SharedPreferences) so
   future launches skip straight to the WebView.
4. To point at a different server later, use the **Change server** menu
   item (or the button shown on a load-failure screen).

## Running the server so your phone can reach it

On your PC, on the same Wi-Fi/LAN as the phone:

```
python server/run.py --host 0.0.0.0
```

Find your PC's LAN IP (`ipconfig` on Windows) and use
`http://<that-ip>:8000` as the server URL in the app. Cleartext (plain
`http://`) traffic is explicitly allowed for this reason — see
`app/src/main/res/xml/network_security_config.xml`. If you deploy the
server behind HTTPS, use `https://` instead; that path is used unchanged
and is the recommended setup outside a trusted LAN.

## Building

Requires: Java (JDK 17+; this project was built and tested with JDK 20) and
the Android SDK (platform 34, build-tools 34.0.0). The Gradle wrapper
handles Gradle itself.

```
set JAVA_HOME=C:\Program Files\Java\jdk-20
set ANDROID_HOME=%LOCALAPPDATA%\Android\Sdk
android\gradlew.bat assembleDebug
```

(On first run, `local.properties` with `sdk.dir=<path to your Android SDK>`
must exist under `android/` — it is git-ignored since it's machine
specific; create it if it's missing.)

The debug APK lands at:

```
android\app\build\outputs\apk\debug\app-debug.apk
```

For a release build (unsigned unless you configure a signing config):

```
android\gradlew.bat assembleRelease
```

## Installing on a phone

Either:

- **ADB** (phone connected via USB with USB debugging enabled):
  ```
  %LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe install -r android\app\build\outputs\apk\debug\app-debug.apk
  ```
- **Copy the APK to the phone** (email, cloud drive, USB file transfer) and
  open it from a file manager. You'll need to allow "Install unknown apps"
  for whichever app you used to open the file (Settings → Apps → Special
  access → Install unknown apps).

## Regenerating the launcher icon

The launcher icon (adaptive icon + legacy PNGs + `android/icon-512.png`) is
generated from a script, not hand-drawn PNGs, so it can be regenerated if
the brand mark changes:

```
env\Scripts\python.exe android\tools\make_icons.py
```

This overwrites the PNGs under `app/src/main/res/mipmap-*`. The adaptive
icon's foreground vector
(`app/src/main/res/drawable/ic_launcher_foreground.xml`) is hand-authored
and is not touched by the script.
