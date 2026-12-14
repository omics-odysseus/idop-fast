"""10x counts -> idopNetworkAPP's default static input, with one EI per cell."""
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from idopnetwork.curve_fitting import power_fitting


def fit_counts(counts, genes, *, block=256, n_samples=30, trim_percent=1., cell_ids=None):
    """Rows are cells. Return the three reference tables and the retained cell IDs."""
    x = csc_matrix(counts, dtype=np.float64, copy=True)
    x.sum_duplicates()
    x.eliminate_zeros()
    n,p = x.shape
    if n == 0 or not (0 <= trim_percent < 100) or p == 0 or block < 1:
        raise ValueError("Empty matrix or invalid trim/block.")
    if not np.isfinite(x.data).all() or np.any(x.data < 0):
        raise ValueError("Use untransformed nonnegative counts.")
    names = pd.Index(genes)
    if names.has_duplicates or len(names) != p:
        raise ValueError("Supply one unique name per column.")
    ids = np.arange(n) if cell_ids is None else np.asarray(cell_ids)
    if ids.shape != (n,):
        raise ValueError("One identifier per row is required.")
    # A fully detected gene can have a strictly positive column minimum.
    ptr = x.indptr
    for j in np.flatnonzero(np.diff(ptr)==n):
        v = x.data[ptr[j]:ptr[j+1]]
        v -= v.min()
    x.data += 1.  # Z_min_add1
    x.data += 1.  # Log10_1p
    np.log10(x.data, out=x.data)
    background = np.log10(2.)
    ei = np.zeros(n)
    # Preserve the original column-addition order, including nearly tied cells.
    for start,end in zip(ptr[:-1],ptr[1:]):
        row = x.indices[start:end]
        changed = ei[row] + x.data[start:end]
        ei += background
        ei[row] = changed
    order = np.argsort(ei,kind="stable")
    axis = np.log1p(ei[order])
    order = order[axis > 0]
    order = order[int(trim_percent/100*len(order)):]
    axis = pd.Index(np.log1p(ei[order]),name="quasi time")
    lookup = np.full(n,-1,dtype=np.intp)
    lookup[order] = np.arange(len(order))
    # The returned response table stays dense for compatibility with downstream code.
    q = np.full((len(order),p),background,order="F")
    params, curves = [], []
    # A separate 1-3 column matmul takes a different reduction path in OpenBLAS.
    # Keep 4-column alignment and absorb the short tail into the preceding block.
    width = max(4, (block // 4)*4)
    left = 0
    while left < p:
        right = p if p-left < width+4 else left+width
        for j in range(left,right):
            a,b = ptr[j:j+2]
            dest = lookup[x.indices[a:b]]
            use = dest>=0
            q[dest[use],j] = x.data[a:b][use]
        frame = pd.DataFrame(q[:,left:right],index=axis,columns=names[left:right],copy=False)
        coeff, grid = power_fitting(frame,n_samples=n_samples)
        params.append(coeff)
        curves.append(grid)
        left = right
    return dict(quasi_dynamic=pd.DataFrame(q,index=axis,columns=names,copy=False),
                curve_params=pd.concat(params),curve_sample=pd.concat(curves,axis=1),
                cell_ids=ids[order])
