"""Minimal wire-compatible Android Emulator controller messages.

Only the fields used by Dawn are described. Protobuf preserves unknown fields;
the RPC names and field numbers match emulator_controller.proto shipped with
Android Emulator 37.2.13. No generated tools are needed at runtime.
"""

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


_file = descriptor_pb2.FileDescriptorProto(
    name="dawn_emulator_controller_subset.proto",
    package="android.emulation.control", syntax="proto3",
)


def _message(name, fields):
    message = _file.message_type.add(name=name)
    for field_name, number, kind, repeated, type_name in fields:
        field = message.field.add(name=field_name, number=number, type=kind,
                                  label=3 if repeated else 1)
        if type_name:
            field.type_name = ".android.emulation.control." + type_name


_message("Rotation", [("rotation", 1, 5, False, None)])
_message("ImageTransport", [("channel", 1, 5, False, None),
                            ("handle", 2, 9, False, None)])
_message("ImageFormat", [("format", 1, 5, False, None),
                         ("rotation", 2, 11, False, "Rotation"),
                         ("width", 3, 13, False, None),
                         ("height", 4, 13, False, None),
                         ("display", 5, 13, False, None),
                         ("transport", 6, 11, False, "ImageTransport")])
_message("Image", [("format", 1, 11, False, "ImageFormat"),
                    ("width", 2, 13, False, None),
                    ("height", 3, 13, False, None),
                    ("image", 4, 12, False, None),
                    ("seq", 5, 13, False, None),
                    ("timestampUs", 6, 4, False, None)])
_message("Touch", [("x", 1, 5, False, None), ("y", 2, 5, False, None),
                   ("identifier", 3, 5, False, None),
                   ("pressure", 4, 5, False, None),
                   ("expiration", 7, 5, False, None)])
_message("TouchEvent", [("touches", 1, 11, True, "Touch"),
                        ("display", 2, 5, False, None)])
_message("AndroidEvent", [("type", 1, 5, False, None),
                          ("code", 2, 5, False, None),
                          ("value", 3, 5, False, None),
                          ("display", 4, 5, False, None)])
_message("InputEvent", [("touch_event", 2, 11, False, "TouchEvent"),
                        ("android_event", 4, 11, False, "AndroidEvent")])
_pool = descriptor_pool.DescriptorPool()
_pool.Add(_file)
for _name in ("ImageTransport", "ImageFormat", "Image", "Touch", "TouchEvent", "AndroidEvent", "InputEvent"):
    globals()[_name] = message_factory.GetMessageClass(
        _pool.FindMessageTypeByName("android.emulation.control." + _name))

RGB888 = 2
TRANSPORT_MMAP = 1
SERVICE = "/android.emulation.control.EmulatorController/"
__all__ = [
    "AndroidEvent", "ImageFormat", "Image", "ImageTransport", "InputEvent",
    "Touch", "TouchEvent", "RGB888", "TRANSPORT_MMAP", "SERVICE",
]
