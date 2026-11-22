"""Thread-local Darwin scheduling requests with explicit numeric readback.

Only the calling thread is changed. Requested QoS is not an effective
latency guarantee and does not expose dynamic scheduler overrides.
"""
from __future__ import annotations

from contextlib import contextmanager
import sys


THREAD_QOS_FIELDS = frozenset({
    "qos_api_available", "qos_target_class", "qos_set_errno",
    "qos_query_before_errno", "qos_query_after_errno",
    "requested_qos_class_before", "requested_qos_relative_priority_before",
    "requested_qos_class", "requested_qos_relative_priority",
})


def _qos_functions():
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
    return ctypes, library.pthread_self(), query, request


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
        ctypes, thread, query, request = _qos_functions()
        result["qos_api_available"] = 1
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


@contextmanager
def collection_thread_qos():
    """Request interactive collection, then restore this caller before PPO.

    An unreadable or unspecified original class is never changed. Readback is
    requested QoS, not effective scheduling or evidence of a latency repair.
    Numeric API failures are diagnostics and do not replace collection errors.
    """
    if sys.platform != "darwin":
        yield {}
        return
    result = {"qos_api_available": 0, "qos_target_class": 0x21,
              "qos_request_attempted": 0, "qos_restore_attempted": 0}
    restore = None
    try:
        try:
            ctypes, thread, query, request = _qos_functions()
            result["qos_api_available"] = 1
            qos, priority = ctypes.c_uint(), ctypes.c_int()
            error = query(thread, ctypes.byref(qos), ctypes.byref(priority))
            result["qos_query_before_errno"] = error
            if not error:
                result.update(requested_qos_class_before=qos.value,
                              requested_qos_relative_priority_before=priority.value)
                # UNSPECIFIED can reflect a permanent legacy-scheduler opt-out and
                # is not a supported class for pthread_set_qos_class_self_np.
                if qos.value in (0x09, 0x11, 0x15, 0x19, 0x21) and -15 <= priority.value <= 0:
                    restore = (qos.value, priority.value)
                    result["qos_request_attempted"] = 1
                    result["qos_set_errno"] = request(0x21, 0)
                    error = query(thread, ctypes.byref(qos), ctypes.byref(priority))
                    result["qos_query_after_errno"] = error
                    if not error:
                        result.update(requested_qos_class=qos.value,
                                      requested_qos_relative_priority=priority.value)
        except (AttributeError, OSError) as error:
            result["qos_setup_exception"] = 1
            if isinstance(getattr(error, "errno", None), int):
                result["qos_setup_errno"] = error.errno
        yield result
    finally:
        if restore is not None:
            result["qos_restore_attempted"] = 1
            result["qos_restore_verified"] = 0
            try:
                result["qos_restore_errno"] = request(*restore)
                error = query(thread, ctypes.byref(qos), ctypes.byref(priority))
                result["qos_query_restored_errno"] = error
                if not error:
                    result.update(restored_qos_class=qos.value,
                                  restored_qos_relative_priority=priority.value)
                    result["qos_restore_verified"] = int(
                        result["qos_restore_errno"] == 0 and (qos.value, priority.value) == restore)
            except Exception as error:
                result["qos_restore_exception"] = 1
                if isinstance(getattr(error, "errno", None), int):
                    result["qos_restore_errno"] = error.errno
