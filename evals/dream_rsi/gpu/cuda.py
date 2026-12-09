"""Compile the bundled kernels and launch them on PyTorch's CUDA stream."""

from contextlib import contextmanager
from ctypes import (
    CDLL, POINTER, addressof, byref, c_char_p, c_int, c_size_t, c_uint, c_void_p,
    create_string_buffer,
)
from importlib.metadata import distribution


def _bind(library, signatures) -> None:
    for name, arguments in signatures.items():
        function = getattr(library, name)
        function.argtypes = arguments
        function.restype = c_int


class CudaCompiler:
    def __init__(self, capability: tuple[int, int]):
        package = distribution("nvidia-cuda-nvrtc-cu12")
        self.nvrtc_version = package.version
        self.nvrtc = CDLL(str(package.locate_file("nvidia/cuda_nvrtc/lib/libnvrtc.so.12")))
        _bind(self.nvrtc, {
            "nvrtcCreateProgram": [POINTER(c_void_p), c_char_p, c_char_p, c_int, c_void_p, c_void_p],
            "nvrtcCompileProgram": [c_void_p, c_int, POINTER(c_char_p)],
            "nvrtcGetProgramLogSize": [c_void_p, POINTER(c_size_t)],
            "nvrtcGetProgramLog": [c_void_p, c_void_p],
            "nvrtcGetPTXSize": [c_void_p, POINTER(c_size_t)],
            "nvrtcGetPTX": [c_void_p, c_void_p],
            "nvrtcDestroyProgram": [POINTER(c_void_p)],
        })
        self.driver = CDLL("libcuda.so.1")
        _bind(self.driver, {
            "cuCtxGetCurrent": [POINTER(c_void_p)],
            "cuCtxSynchronize": [],
            "cuDriverGetVersion": [POINTER(c_int)],
            "cuGetErrorName": [c_int, POINTER(c_char_p)],
            "cuModuleLoadData": [POINTER(c_void_p), c_void_p],
            "cuModuleGetFunction": [POINTER(c_void_p), c_void_p, c_char_p],
            "cuModuleUnload": [c_void_p],
            "cuLaunchKernel": [c_void_p, *([c_uint] * 7), c_void_p, POINTER(c_void_p), c_void_p],
        })
        self.architecture = f"compute_{capability[0]}{capability[1]}"
        version = c_int()
        self._driver_call("cuDriverGetVersion", byref(version))
        self.driver_api = f"{version.value // 1000}.{version.value % 1000 // 10}"

    def _nvrtc_call(self, name, *args) -> None:
        code = getattr(self.nvrtc, name)(*args)
        if code:
            raise RuntimeError(f"{name} failed with NVRTC status {code}")

    def _driver_call(self, name, *args) -> None:
        code = getattr(self.driver, name)(*args)
        if code:
            error = c_char_p()
            self.driver.cuGetErrorName(code, byref(error))
            detail = error.value.decode() if error.value else str(code)
            raise RuntimeError(f"{name} failed with {detail}")

    def _compile(self, source: bytes):
        program = c_void_p()
        self._nvrtc_call("nvrtcCreateProgram", byref(program), source, b"kernelbench.cu", 0, None, None)
        try:
            options = (c_char_p * 2)(f"--gpu-architecture={self.architecture}".encode(), b"--std=c++17")
            if self.nvrtc.nvrtcCompileProgram(program, len(options), options):
                size = c_size_t()
                self._nvrtc_call("nvrtcGetProgramLogSize", program, byref(size))
                log = create_string_buffer(size.value)
                self._nvrtc_call("nvrtcGetProgramLog", program, log)
                raise RuntimeError(f"NVRTC compilation failed for {self.architecture}: {log.value.decode(errors='replace')}")
            size = c_size_t()
            self._nvrtc_call("nvrtcGetPTXSize", program, byref(size))
            ptx = create_string_buffer(size.value)
            self._nvrtc_call("nvrtcGetPTX", program, ptx)
            return ptx
        finally:
            self._nvrtc_call("nvrtcDestroyProgram", byref(program))

    @contextmanager
    def load(self, source: bytes):
        context = c_void_p()
        self._driver_call("cuCtxGetCurrent", byref(context))
        if not context:
            raise RuntimeError("PyTorch has no current CUDA context for the selected device.")
        module = c_void_p()
        self._driver_call("cuModuleLoadData", byref(module), self._compile(source))
        try:
            yield module
        finally:
            # PyTorch's stream may still have work queued when a benchmark fails.
            try:
                self._driver_call("cuCtxSynchronize")
            finally:
                self._driver_call("cuModuleUnload", module)

    def kernel(self, module, name: str):
        function = c_void_p()
        self._driver_call("cuModuleGetFunction", byref(function), module, name.encode())
        return function

    def launch(self, function, grid: tuple[int, int], block: int, stream: int, *args) -> None:
        params = (c_void_p * len(args))(*(addressof(arg) for arg in args))
        self._driver_call("cuLaunchKernel", function, *grid, 1, block, 1, 1, 0, stream, params, None)
