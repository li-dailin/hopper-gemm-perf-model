"""Thin cuBLAS 12 wrapper. C-row = A-row @ B-row.T via C-col = B-col.T @ A-col."""
import ctypes as ct
from importlib.util import find_spec
from pathlib import Path

P,I=ct.c_void_p,ct.c_int

def library(package, name):
    spec = find_spec("nvidia." + package)
    if not spec or not spec.submodule_search_locations:
        raise RuntimeError(f"missing NVIDIA package {package}")
    files = [Path(folder) / "lib" / name for folder in spec.submodule_search_locations]
    path, = [file for file in files if file.is_file()]
    return ct.CDLL(str(path))


GEMM_ARGS=[P,I,I,I,I,I,P,P,I,I,P,I,I,P,P,I,I,I,I]


def check(status):
    if status:
        raise RuntimeError(f'cuBLAS status {status}')


def args(handle,a,b,out,alpha,beta):
    m,k=a.shape
    n,kb=b.shape
    assert k==kb and tuple(out.shape)==(m,n)
    assert a.is_contiguous() and b.is_contiguous() and out.is_contiguous()
    # OP_T, OP_N, FP16 input (2), FP32 output (0), COMPUTE_32F (68), default (-1).
    return (handle,1,0,n,m,k,ct.byref(alpha),b.data_ptr(),2,k,a.data_ptr(),2,k,
            ct.byref(beta),out.data_ptr(),0,n,68,-1)


class Blas:
    def __init__(self,stream,workspace):
        lib=library("cublas", "libcublas.so.12")
        self.lib=lib
        assert workspace.is_cuda and workspace.is_contiguous()
        assert workspace.element_size()==1 and workspace.numel()==32<<20
        assert workspace.data_ptr()%256==0 and stream.cuda_stream!=0
        self.ws=workspace
        self.h=P()
        check(lib.cublasCreate_v2(ct.byref(self.h)))
        check(lib.cublasSetStream_v2(self.h,P(stream.cuda_stream)))
        check(lib.cublasSetWorkspace_v2(self.h,P(workspace.data_ptr()),ct.c_size_t(workspace.numel())))
        check(lib.cublasSetMathMode(self.h,16))
        mode,version=I(),I()
        check(lib.cublasGetMathMode(self.h,ct.byref(mode)))
        check(lib.cublasGetVersion_v2(self.h,ct.byref(version)))
        assert mode.value==16 and version.value==120103, (mode.value,version.value)
        self.version=version.value
        self.alpha,self.beta=ct.c_float(1),ct.c_float(0)
        lib.cublasGemmEx.argtypes=GEMM_ARGS
        lib.cublasGemmEx.restype=I

    def prepare(self,a,b,out):
        packed=args(self.h,a,b,out,self.alpha,self.beta)
        return lambda:check(self.lib.cublasGemmEx(*packed))

    def close(self):
        check(self.lib.cublasDestroy_v2(self.h))
