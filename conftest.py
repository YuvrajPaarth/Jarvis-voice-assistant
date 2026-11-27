"""
conftest.py – stub heavy imports BEFORE Jarvis is imported anywhere.
This must run before any test-module-level import of Jarvis.
"""
import sys
import types

# ---- pyaudio stub ----
_pyaudio = types.ModuleType("pyaudio")
_pyaudio.paInt16 = 8
class _PA:
    def open(self, **kw): return self
    def read(self, n, **kw): return b"\x00" * n * 2
    def stop_stream(self): pass
    def close(self): pass
    def get_sample_size(self, fmt): return 2
    def terminate(self): pass
_pyaudio.PyAudio = _PA
sys.modules.setdefault("pyaudio", _pyaudio)

# ---- whisper stub ----
_whisper = types.ModuleType("whisper")
class _WM:
    def transcribe(self, path, **kw):
        return {"text": ""}
_whisper.load_model = lambda name: _WM()
sys.modules.setdefault("whisper", _whisper)

# ---- tkinter stubs (tk + sub-modules) ----
for _m in ("tkinter", "tkinter.ttk", "tkinter.messagebox", "tkinter.filedialog"):
    if _m not in sys.modules:
        _mod = types.ModuleType(_m)
        # Enough surface area that Jarvis's module-level code doesn't crash
        for _attr in ("Tk", "Canvas", "Label", "Button", "Text", "StringVar",
                       "Frame", "END", "DISABLED", "NORMAL", "WORD",
                       "NW", "NE", "SW", "SE", "W", "E", "N", "S"):
            setattr(_mod, _attr, type(_attr, (), {
                "__init__": lambda self, *a, **kw: None,
                "__call__": lambda self, *a, **kw: None,
                "pack": lambda self, *a, **kw: None,
                "place": lambda self, *a, **kw: None,
                "config": lambda self, *a, **kw: None,
                "configure": lambda self, *a, **kw: None,
                "after": lambda self, *a, **kw: None,
                "set": lambda self, *a, **kw: None,
                "get": lambda self, *a, **kw: "",
                "bind": lambda self, *a, **kw: None,
                "insert": lambda self, *a, **kw: None,
                "delete": lambda self, *a, **kw: None,
                "tag_config": lambda self, *a, **kw: None,
                "tag_raise": lambda self, *a, **kw: None,
                "coords": lambda self, *a, **kw: None,
                "itemconfig": lambda self, *a, **kw: None,
                "create_oval": lambda self, *a, **kw: 0,
                "create_text": lambda self, *a, **kw: 0,
                "winfo_screenwidth": lambda self: 1920,
                "winfo_screenheight": lambda self: 1080,
                "geometry": lambda self, *a, **kw: None,
                "attributes": lambda self, *a, **kw: None,
                "overrideredirect": lambda self, *a, **kw: None,
                "title": lambda self, *a, **kw: None,
                "mainloop": lambda self: None,
                "destroy": lambda self: None,
            }))
        sys.modules[_m] = _mod
