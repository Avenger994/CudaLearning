import ctypes
import os

dllPath = "../../x64/DLLExport/CudaPythonDLL.dll"


if not os.path.exists(dllPath):
    print(f"Error: Could not Find file at {dllPath}")
    print(f"Current Working Directory is: {os.getcwd()}")
else:
    print("Success: DLL file found on disk.")


lib = ctypes.CDLL(dllPath)
lib.VectorAdd.argtypes = [
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int
]


