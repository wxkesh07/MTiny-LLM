# Building the mobile apps

Two native clients live in this repo, both wrapping `core/include/mtiny/api.h`:

| App | Path | UI | Native bridge |
| --- | --- | --- | --- |
| Android | `android/` | Kotlin + Compose | `android/app/src/main/cpp/mtiny_jni.cpp` (JNI) |
| iOS | `ios/` | SwiftUI | `ios/TinyLLM/Mtiny/MTinyEngine.mm` (ObjC++, Swift bridging header) |

Both are arm64‑only and stream tokens from `Context::generate_stream`.

---

## Android

### Prerequisites

- JDK 17 and Android Studio (it generates the Gradle wrapper for you; this
  repo intentionally ships no `gradlew`).
- SDK platform 35, **NDK**, and **CMake 3.22.1** from the SDK Manager
  (Settings → Languages & Frameworks → Android SDK → SDK Tools).
- The **Vulkan SDK's `glslc`** on your `PATH` (or `VULKAN_SDK` set).
  The CPU backend compiles `core/src/cpu/shaders/*.comp.glsl` into embedded
  SPIR-V headers at configure time; without `glslc` the native build stops at
  `fatal error: 'matmul.spv.h' file not found`. This is the most common
  Android build failure.

### Build and run

```bash
# Once, in Android Studio: File → Open → android/  (accept the wrapper prompt)
cd android
./gradlew :app:assembleDebug          # or Run ▶ on an arm64 device/emulator
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

The native build compiles the engine from the repo root, so keep `android/`
inside this checkout.

### Where the GGUF goes

One of these, checked in order (`ModelStore` in `Models.kt`):

1. **App-specific external files** — the quickest, no rebuild:
   ```bash
   adb push tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
     /sdcard/Android/data/com.mtiny.chat/files/
   ```
   (create the `files` directory first if `adb` complains:
   `adb shell mkdir -p /sdcard/Android/data/com.mtiny.chat/files`)
2. Internal storage: `/data/data/com.mtiny.chat/files/models/` (needs root).
3. Bundled asset `app/src/main/assets/models/<name>.gguf`, copied to internal
   storage on first load. Adds ~640 MB to the APK; option 1 is better.

Then tap **Load TinyLlama 1.1B**. Native logs use the logcat tag `MTinyJNI`.

### Backend status on Android

**CPU** is the only backend that can initialize, and the only one offered. It
is a Vulkan‑compute backend, so the device needs a working Vulkan driver.

`create_backend()` returns `nullptr` for `METAL` and `VULKAN` in
`core/src/api.cpp` (neither backend has sources in this tree), so those options
were removed from the settings sheet rather than left as guaranteed failures.
The backend picker hides itself while `Backend` has a single case and returns
on its own when a second one is added.

**A device connected for `adb` is required** — an emulator usually has no
usable Vulkan compute support. If loading fails, logcat shows
`InferenceEngine::init failed`.

---

## iOS

### Prerequisites

- macOS with Xcode. **Xcode 26 / iOS 26 SDK** for the liquid‑glass surface;
  older Xcode builds still compile and fall back to `.ultraThinMaterial`
  (guarded with `#if compiler(>=6.2)` in `Theme.swift`).
- [XcodeGen](https://github.com/yonaskolb/XcodeGen): `brew install xcodegen`.

### Build and run

```bash
# 1. Static libs: mtiny-core + llama.cpp → ios/libmtiny/lib
chmod +x ios/build-core.sh
./ios/build-core.sh

# 2. Generate and open the Xcode project
cd ios
xcodegen generate
open MTinyChat.xcodeproj
```

Then set a signing team on the `MTinyChat` target and Run on an arm64 device
or simulator. Re-run `build-core.sh` after changing anything under `core/`.
`xcodegen generate` must be re-run after editing `project.yml`.

### Where the GGUF goes

Either:

- **Documents folder, no rebuild** — the app declares `UIFileSharingEnabled` +
  `LSSupportsOpeningDocumentsInPlace`, so the app's folder appears in the
  Files app under *On My iPhone → MTiny*, and in Finder under the app's
  *Files* tab. Drop `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` there.
- **Bundled** — drag the GGUF into the Xcode target and make sure it is in
  *Copy Bundle Resources*; `ModelLocator` falls back to `Bundle.main`.

`ModelLocator` checks Documents first, then the bundle.

### Backend status on iOS — inference does not run yet

This is a real gap, not a configuration problem:

- `create_backend(BackendType::METAL)` returns `nullptr` — the Metal backend is
  unimplemented (`core/src/metal/` holds only an empty `shaders/` directory).
- `build-core.sh` passes `-DBUILD_CPU_BACKEND=OFF`, because the CPU backend is
  Vulkan-compute and Vulkan does not exist on iOS.

So `InferenceEngine::init` fails for every choice and the app shows
*"No compute backend is available on this platform yet."* The UI, streaming
plumbing, chat template and model discovery are complete and are exercised the
moment a real backend lands (either implement `src/metal` or add a plain
CPU/ggml path). `Metal` is no longer offered in the picker for the same reason
it can never load; the picker reappears when `ComputeBackend` gains a second
case.

---

## What was verified here, and what was not

This machine has no JDK, Android SDK/NDK or Xcode, so **neither app has been
compiled**. The review was static:

- JNI symbols match the Kotlin `external` declarations 1:1, and the
  `MTinyEngine` ObjC signatures match their Swift call sites.
- `mtiny::InferenceEngine` / `Config` member names used by both bridges exist
  in `core/include/mtiny/api.h` and `context.h`.
- Fixed while reviewing, all of which would have broken a build:
  - root/core CMake enabled the Metal and Vulkan backends even though their
    source files are absent (`add_library` on missing files); now enabled only
    when the sources exist.
  - iOS link step was missing `-lggml` and `-lggml-base`.
  - `glassEffect` was referenced behind `#available(iOS 26.0, *)`, which is a
    compile error on an older SDK; now behind `#if compiler(>=6.2)`.
  - ObjC++ used the GNU `?:` extension on `prompt.UTF8String`.
  - iOS had no file-sharing keys, so the Documents-folder route was invisible
    to the Files app.

Expect to fix version drift on the first real build: AGP 8.5.2 / Kotlin 1.9.24 /
Compose BOM 2024.09.03 are pinned in `android/`, and Android Studio's wrapper
prompt will decide the Gradle version.

### Engine lifetime across threads

Both bridges keep the engine in a `std::shared_ptr`; generation takes its own
copy, and teardown only drops a reference (`nativeDestroy` / `-shutdown`) rather
than freeing anything a streaming call is inside. The last reference releases
the engine, and `~InferenceEngine()` (which calls `shutdown()`) runs on the
thread that finished last.

- Android: Kotlin holds an opaque id, never a pointer. Every JNI entry point
  looks the handle up in a mutex‑guarded registry, so a call that races with
  `nativeDestroy` returns `JNI_FALSE` instead of touching freed memory. Close
  order is cancel‑then‑destroy.
- iOS: `_engine` is mutex‑guarded; `-shutdown` moves the `shared_ptr` out and
  drops it, and the generation block captures its own copy (plus `self`, so the
  cancel flag outlives the loop).

### Known rough edges left as-is

- `ChatViewModel` captures the non-Sendable `MTinyEngine` in a `Task.detached`
  closure. Fine under Swift 5 language mode (warning), an error under Swift 6
  strict concurrency.
