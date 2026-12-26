"""Opt-in H200 NVL benchmark. The CPU reproduction never imports this module."""
import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic as now

from shapes import MODES, SEEDS, DIMS, TARGETS, inputs, order


def receipt():
    assert torch.__version__ == "2.4.0+cu121" and torch.version.cuda == "12.1"
    assert triton.__version__ == "3.0.0"
    assert torch.cuda.device_count() == 1
    prop = torch.cuda.get_device_properties(0)
    assert prop.name == "NVIDIA H200 NVL" and prop.multi_processor_count == 132
    assert torch.cuda.get_device_capability() == (9, 0)
    rt = library("cuda_runtime", "libcudart.so.12")
    driver, runtime = ct.c_int(), ct.c_int()
    assert rt.cudaDriverGetVersion(ct.byref(driver)) == 0
    assert rt.cudaRuntimeGetVersion(ct.byref(runtime)) == 0
    assert driver.value >= runtime.value == 12010
    bus = ct.create_string_buffer(32)
    assert rt.cudaDeviceGetPCIBusId(bus, len(bus), 0) == 0

    def guard():
        # Only check the selected device. Do not persist process or bus identifiers.
        pids = subprocess.check_output(
            ["nvidia-smi", "-i", bus.value.decode(), "--format=csv,noheader,nounits",
             "--query-compute-apps=pid"], text=True, timeout=5)
        if any(s.strip() != str(os.getpid()) for s in pids.splitlines()):
            raise RuntimeError("another compute process is present")

    guard()
    return guard


def reference(a, b, lib):
    m, k = a.shape
    n, kb = b.shape
    assert a.dtype == b.dtype == np.int8 and k == kb
    assert a.flags.c_contiguous and b.flags.c_contiguous
    assert m % 4 == n % 4 == k % 16 == 0 and 4*k < 2**24
    assert all(x.min() >= -2 and x.max() <= 2 for x in (a, b))
    c = np.empty((m, n), dtype=np.int32)
    lib.reference.argtypes = [ct.c_void_p]*3 + [ct.c_int]*3
    lib.reference.restype = None
    lib.reference(a.ctypes.data, b.ctypes.data, c.ctypes.data, m, n, k)
    assert c.min() >= -4*k and c.max() <= 4*k
    ii = [0,1,3,4,17,63,64,256,511,512,1023]
    jj = [0,1,3,4,26,63,127,128,1023,2048,3583]
    assert np.array_equal(c[np.ix_(ii,jj)], a[ii].astype("int64") @ b[jj].astype("int64").T)
    return c


def execute(a,b,gold,blas,smoke=False):
    m,k=a.shape
    n=b.shape[0]
    dim=(m,n,k)
    assert dim in DIMS and a.dtype==b.dtype==torch.float16 and gold.dtype==torch.float32
    assert b.shape==(n,k) and gold.shape==(m,n) and m%64==n%128==k%64==0
    assert all(x.is_contiguous() and x.is_cuda and x.device.index==0 for x in (a,b,gold))
    t=now()
    raw=torch.full((m*n+256,),-123456.,dtype=torch.float32,device='cuda')
    c=raw[128:-128].view(m,n)
    assert c.data_ptr()%256==a.data_ptr()%256==b.data_ptr()%256==0
    da=descriptor(a,64)
    db={bn:descriptor(b,bn) for bn in (64,128)}
    def kernel(q):
        bn,stages=map(int,q.split('/'))
        return project[(m//64,n//bn)](da,db[bn],c,n,k,bn,num_warps=4,num_stages=stages)
    def verify():
        # All reference elements are bounded integers. Equality also rejects NaN and infinity.
        assert c.shape==gold.shape and torch.equal(c,gold), (dim,'reference mismatch')
        assert (raw[:128]==-123456).all().item() and (raw[-128:]==-123456).all().item()
    arms=MODES if short else MODES+['cuBLAS']
    native=blas.prepare(a,b,c) if blas else None
    torch.cuda.synchronize()
    setup=now()-t
    graphs={}
    prep={}
    for q in arms:
        fn=native if q=='cuBLAS' else lambda:kernel(q)
        c.fill_(float('nan'))
        torch.cuda.synchronize()
        t=now()
        obj=fn()
        torch.cuda.synchronize()
        meta=dict(first_s=now()-t)
        if obj is not None:
            ptx=obj.asm['ptx']
            assert 'wgmma.mma_async' in ptx and 'cp.async.bulk.tensor' in ptx
            meta['shared_bytes']=obj.metadata.shared
        t=now()
        verify()
        meta['check_first_s']=now()-t
        if not smoke:
            t=now()
            g=torch.cuda.CUDAGraph()
            g.capture_begin()
            try:
                for _ in range(12):
                    fn()
            finally:
                g.capture_end()
            graphs[q]=g
            meta['capture_s']=now()-t
            t=now()
            c.fill_(float('nan'))
            g.replay()
            verify()
            meta['check_graph_s']=now()-t
            t=now()
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            meta['warm_s']=now()-t
            t=now()
            verify()
            meta['check_warm_s']=now()-t
        prep[q]=meta
    rows=[]
    if not smoke:
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        end.record()
        end.synchronize()
        for rep in range(1 if short else 9):
            for q in order(seed,dim,rep,short):
                c.fill_(float('nan'))
                torch.cuda.synchronize()
                t=now()
                begin.record()
                graphs[q].replay()
                end.record()
                end.synchronize()
                wall=now()-t
                us=begin.elapsed_time(end)*1000/12
                assert math.isfinite(us) and us>0
                t=now()
                verify()
                rows.append(dict(rep=rep,q=q,us=us,wall_s=wall,check_s=now()-t,correct=True))
    return dict(dim=dim,descriptor_and_output_s=setup,prep=prep,rows=rows)


def smoke_test(blas):
    # Index-coded row and column patterns, same long-K geometry as a real query.
    m,n,k=64,3584,18944
    a=np.zeros((m,k),dtype=np.int8)
    b=np.zeros((n,k),dtype=np.int8)
    ix=np.arange(m)
    jx=np.arange(n)
    for t in range(6):
        a[:,t]=(ix//5**t)%5-2
        b[:,t]=(jx//5**t)%5-2
    ref=a[:,:6].astype('int32')@b[:,:6].astype('int32').T
    return execute(half(a),half(b),torch.from_numpy(ref).cuda().float(),blas,True)


def half(x):
    return torch.from_numpy(x).cuda().half()



def measure(lib):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    guard = receipt()
    stream = torch.cuda.Stream()
    report = dict(seed=seed, mode="short" if short else "main", shapes=[])
    with torch.cuda.stream(stream):
        assert torch.cuda.current_stream().cuda_stream == stream.cuda_stream != 0
        blas = None if short else Blas(stream, torch.empty(32<<20, dtype=torch.uint8, device="cuda"))
        try:
            if not short and seed == SEEDS[0]:
                report["smoke"] = smoke_test(blas)
            for k in (3584, 18944):
                x, y = inputs(seed, k)
                gold = torch.from_numpy(reference(x, y, lib)).cuda().float()
                a, b = half(x), half(y)
                torch.cuda.synchronize()
                for m, _, family in (TARGETS if short else DIMS):
                    if family != k:
                        continue
                    guard()
                    result = execute(a[:m], b, gold[:m], blas)
                    times = result["rows"]
                    result["median_us"] = {q: median(r["us"] for r in times if r["q"] == q)
                                           for q in result["prep"]}
                    report["shapes"].append(result)
                del x, y, a, b, gold
            torch.cuda.synchronize()
            guard()
        finally:
            if blas is not None:
                blas.close()
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dedicated-h200", action="store_true", required=True,
                     help="Confirm exclusive use of one H200 NVL")
    cli.add_argument("--seed", choices=SEEDS, type=int, required=True)
    cli.add_argument("--mode", choices=("main", "short"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if not __debug__ or args.output.exists() or not args.output.parent.is_dir():
        cli.error("Enable assertions and choose a new file in an existing directory")
    seed, short = args.seed, args.mode == "short"
    import numpy as np
    from kernel import torch, triton, project, descriptor
    from blas import Blas, library

    with TemporaryDirectory() as folder:
        so = Path(folder) / "reference.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-march=native",
                        "-shared", "-fPIC", Path(__file__).with_name("reference.cpp"), "-o", so],
                       check=True)
        result = measure(ct.CDLL(str(so)))
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
