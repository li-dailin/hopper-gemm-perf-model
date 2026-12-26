import torch
import triton
import triton.language as tl
from triton.runtime import driver


@triton.jit
def project(A, B, C, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0) * 64
    n = tl.program_id(1) * BN
    acc = tl.full((64, BN), 0.0, tl.float32)
    for block in range(K // 64):
        lhs = tl._experimental_descriptor_load(A, [m, block * 64], [64, 64], tl.float16)
        rhs = tl._experimental_descriptor_load(B, [n, block * 64], [BN, 64], tl.float16)
        acc += tl.dot(lhs, tl.trans(rhs))
    i = m + tl.arange(0, 64)
    j = n + tl.arange(0, BN)
    tl.store(C + i[:, None] * N + j[None, :], acc)


def descriptor(matrix, height):
    storage = torch.empty(128, dtype=torch.uint8)
    assert storage.data_ptr() % 64 == 0
    driver.active.utils.fill_2d_tma_descriptor(matrix.data_ptr(), *matrix.shape,
                                              height, 64, matrix.element_size(), storage.numpy())
    return storage.cuda()


