"""Thread-local Darwin scheduling requests with explicit numeric readback.

Only the calling thread is changed. Requested QoS is not an effective
latency guarantee and does not expose dynamic scheduler overrides.
"""
from __future__ import annotations

import sys


THREAD_QOS_FIELDS = frozenset({
    "qos_api_available", "qos_target_class", "qos_set_errno",
    "qos_query_before_errno", "qos_query_after_errno",
    "requested_qos_class_before", "requested_qos_relative_priority_before",
    "requested_qos_class", "requested_qos_relative_priority",
})


def request_interactive_thread_qos() -> dict[str, int]:
    """Request USER_INTERACTIVE for this pipeline thread on Darwin only.

    Values and signatures follow the local SDK's sys/qos.h and pthread/qos.h.
    Failures remain numeric diagnostics; they never imply a successful change.
    """
    if sys.platform != "darwin":
        return {}
    target = 0x21  # QOS_CLASS_USER_INTERACTIVE, not USER_INITIATED (0x19).
    result = {"qos_api_available": 0, "qos_target_class": target}
    try:
        import ctypes
        library = ctypes.CDLL(None)
        library.pthread_self.argtypes = []
        library.pthread_self.restype = ctypes.c_void_p
        query = library.pthread_get_qos_class_np
        query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_int)]
        query.restype = ctypes.c_int
        request = library.pthread_set_qos_class_self_np
        request.argtypes = [ctypes.c_uint, ctypes.c_int]
        request.restype = ctypes.c_int
        result["qos_api_available"] = 1
        thread = library.pthread_self()
        qos, priority = ctypes.c_uint(), ctypes.c_int()
        error = query(thread, ctypes.byref(qos), ctypes.byref(priority))
        result["qos_query_before_errno"] = error
        if not error:
            result.update(requested_qos_class_before=qos.value,
                          requested_qos_relative_priority_before=priority.value)
        result["qos_set_errno"] = request(target, 0)
        error = query(thread, ctypes.byref(qos), ctypes.byref(priority))
        result["qos_query_after_errno"] = error
        if not error:
            result.update(requested_qos_class=qos.value,
                          requested_qos_relative_priority=priority.value)
    except (AttributeError, OSError) as error:
        result["qos_api_available"] = 0
        if isinstance(getattr(error, "errno", None), int):
            result["qos_set_errno"] = error.errno
    return result
