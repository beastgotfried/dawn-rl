The message and field definitions in this package are a minimal wire-compatible
subset of Android Emulator's `emulator_controller.proto`, copyright 2018 The
Android Open Source Project, licensed under Apache License 2.0:
https://www.apache.org/licenses/LICENSE-2.0

Reference version inspected: Android Emulator 37.2.13, build 16740729.
Source: https://android.googlesource.com/platform/external/qemu/+/emu-master-dev/android/android-grpc/android/emulation/control/emulator_controller.proto

The Python descriptor construction is specific to this project. This is not an
official or complete Android Emulator SDK. Only streamScreenshot and sendTouch
are used. Omitted fields remain protobuf unknown fields. Integration must check
geometry, orientation, image encoding, and timestamp behavior on its device.
