"""Threaded sparse matrix-vector products.

SciPy's sparse kernels release the global interpreter lock, so a CSR product split into
row blocks runs in parallel in a thread pool.  The blocks are views of the matrix's
arrays (no copy), cached on the matrix, and balanced by their number of non-zeros, so
updates of the values in place (CompressedHierarchy.update) stay visible.

Thread count: set_num_threads(n), else the environment variable NND_NUM_THREADS, else 1.
Threading is opt-in: sparse products of the sizes met here (up to about 10^6 non-zeros) are
limited by memory bandwidth, and on two cores they gained 0-40 % per product and at most
about 9 % end to end, where assembly and preconditioner setup dominate.  Products with
fewer than MIN_NNZ non-zeros per thread run serially (the dispatch costs more than it saves).
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

MIN_NNZ = 50_000
_threads = None
_pool = None


def _default_threads():
    v = os.environ.get("NND_NUM_THREADS")
    if v:
        try:
            return max(1, int(v))
        except ValueError:
            pass
    return 1


def get_num_threads():
    global _threads
    if _threads is None:
        _threads = _default_threads()
    return _threads


def set_num_threads(n):
    """Number of threads for the sparse products of the stationary solvers (>= 1)."""
    global _threads, _pool
    n = max(1, int(n))
    if n != _threads and _pool is not None:
        _pool.shutdown(wait=True); _pool = None
    _threads = n


def _get_pool(n):
    global _pool
    n = max(1, n)
    if _pool is None or _pool._max_workers != n:
        if _pool is not None:
            _pool.shutdown(wait=True)
        _pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="nnd")
    return _pool


def _row_blocks(M, n):
    """n row blocks of the CSR matrix M with about equal non-zeros (views, cached)."""
    key = (n, M.data.ctypes.data, M.indices.ctypes.data, M.shape)
    cached = getattr(M, "_nnd_blocks", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    ip = M.indptr
    cuts = np.searchsorted(ip, np.linspace(0, ip[-1], n + 1)).clip(0, M.shape[0])
    cuts[0], cuts[-1] = 0, M.shape[0]
    cuts = np.unique(cuts)
    blocks = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        s, e = ip[a], ip[b]
        blk = sp.csr_matrix((M.data[s:e], M.indices[s:e], ip[a:b + 1] - s),
                            shape=(b - a, M.shape[1]), copy=False)
        blocks.append((int(a), int(b), blk))
    try:
        M._nnd_blocks = (key, blocks)
    except AttributeError:
        pass
    return blocks


def pmv(M, x):
    """M @ x for a sparse matrix M and a vector x, threaded over row blocks when large."""
    n = get_num_threads()
    if n == 1 or not sp.isspmatrix_csr(M) and not isinstance(M, sp.csr_array) \
            or M.nnz < MIN_NNZ * 2 or x.ndim != 1:
        return M @ x
    n = min(n, max(1, M.nnz // MIN_NNZ))
    blocks = _row_blocks(M, n)
    out = np.empty(M.shape[0], np.result_type(M.dtype, x.dtype))

    def work(t):
        a, b, blk = t
        out[a:b] = blk @ x

    pool = _get_pool(n - 1) if n > 1 else None
    futs = [pool.submit(work, t) for t in blocks[1:]]   # the caller does the first block
    work(blocks[0])
    for f in futs:
        f.result()
    return out


def pmap(fn, items):
    """[fn(i) for i in items], in a thread pool when more than one thread is set (fn should
    spend its time in GIL-releasing kernels).  At most `threads` results are pending at a
    time, so memory stays bounded."""
    n = get_num_threads(); items = list(items)
    if n == 1 or len(items) < 2:
        return [fn(i) for i in items]
    pool = _get_pool(n); out = [None] * len(items); pending = {}
    for idx, it in enumerate(items):
        pending[idx] = pool.submit(fn, it)
        if len(pending) >= n:
            j = min(pending); out[j] = pending.pop(j).result()
    for j in sorted(pending):
        out[j] = pending[j].result()
    return out
