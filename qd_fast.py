"""CPU extension of idopNetworkAPP d950073a, static IDOPRegressor only.
Formulae, ordering, LASSO, constraints and model selection follow Yu Wang's
construction.py (packages/idopnetwork, declared MIT). No global patching.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import cvxpy as cp
try:
    from construction import IDOPRegressor, _build_groups, align_response_to_design
except ModuleNotFoundError:
    from idopnetwork.network.construction import IDOPRegressor, _build_groups, align_response_to_design


class _Direction:
    """One constraint family for a fixed basis width within one order."""
    def __init__(self, model, n, width, own, direction):
        self.basis = b = cp.Parameter((n, width))
        self.response = y = cp.Parameter(n)
        self.initial = cp.Parameter() if model.nonneg_self else None
        self.theta = theta = cp.Variable(width)
        s = np.arange(own)
        c = np.arange(own, width)
        constraints = []
        self.mean = None
        self.own = own
        if len(c) and model.enforce_effect_constraints:
            self.mean = cp.Parameter(len(c))
            v = b[:, c] @ theta[c]
            if n > 1:
                v = v[1:]
            if direction == "self_above_total":
                constraints.extend([v <= -1e-6, -(self.mean @ theta[c]) >= 1e-6])
            else:
                constraints.extend([v >= 1e-6, self.mean @ theta[c] >= 1e-6])
        if model.nonneg_self:
            constraints.append(self.initial + b[:, s] @ theta[s] >= 0.)
        penalty = 1e-6 * cp.sum_squares(theta)
        if len(c):
            scale = max(float(model.alpha), 1e-6)*1e-4 * model.cross_weight_ratio
            penalty += scale * cp.norm1(theta[c])
        self.problem = cp.Problem(cp.Minimize(cp.sum_squares(y-b@theta) + penalty), constraints)

    def solve(self, basis, response, initial):
        self.basis.value = basis
        self.response.value = response
        if self.mean is not None:
            # Match the reference: add cross rows in order, then multiply by 1/m.
            rows = basis[1 if len(basis)>1 else 0:,self.own:]
            self.mean.value = np.add.accumulate(rows,axis=0)[-1]*(1./len(rows))
        if self.initial is not None:
            self.initial.value = initial
        # Cache the parameterization, not a previous target's solution.
        try:
            data,chain,inverse = self.problem.get_problem_data(cp.CLARABEL)
            # DPP leaves explicit zeros in A. Preserve the unparameterized solver sparsity.
            data["A"].eliminate_zeros()
            sol = chain.solve_via_data(self.problem,data,warm_start=False)
            self.problem.unpack_results(sol,chain,inverse)
        except cp.error.SolverError:
            self.problem.solve(solver=cp.SCS, warm_start=False, verbose=False)
        if self.problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return self.theta.value


class FastIDOP(IDOPRegressor):
    def __init__(self, *args, templates=True, sparse_effect=True, reuse_basis=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.templates = templates
        self.sparse_effect = sparse_effect
        self.reuse_basis = reuse_basis
        self._bases = {}
        self.templates_built = self.basis_calls = self.basis_builds = 0

    def fit(self, *args, **kwargs):
        self._bases.clear()
        self.templates_built = self.basis_calls = self.basis_builds = 0
        super().fit(*args, **kwargs)
        self._bases = {k:v for k,v in self._bases.items() if k[0] == self.max_order}
        return self

    def _design(self, sample):
        self.basis_calls += 1
        key = self.max_order, self.basis_decay
        stored = self._bases.get(key)
        if self.reuse_basis and stored is not None and stored[0].equals(sample):
            return stored[1].copy()
        self.basis_builds += 1
        x = super()._design(sample)
        if self.reuse_basis:
            self._bases[key] = sample.copy(), x.copy()
        return x

    def effect(self, power_function_sample_df):
        if not self.sparse_effect or self.coef_ is None:
            return super().effect(power_function_sample_df)
        x = self._design(power_function_sample_df).drop(columns=["intercept"])
        names = list(power_function_sample_df.columns)
        p, r = len(names), self._group_size()
        basis = x.to_numpy().reshape(len(x), p, r)
        weights = self.coef_.loc[x.columns].to_numpy().reshape(p, r, -1)
        active = np.any(weights != 0., axis=1)
        result = []
        for j in range(weights.shape[2]):
            keep = np.flatnonzero(active[:,j])
            values = np.zeros((len(x),p))
            if keep.size:
                values[:,keep] = np.nansum(basis[:,keep,:]*weights[keep,:,j], axis=2)
            result.append(pd.DataFrame(values, index=x.index, columns=names))
        return result

    def _fit_one_order(self, power_function_sample_df, quasi_dynamic_df, intercept_values):
        if not self.templates:
            return super()._fit_one_order(power_function_sample_df, quasi_dynamic_df, intercept_values)
        x = self._design(power_function_sample_df)
        y = align_response_to_design(quasi_dynamic_df, x.index).values.astype(float)
        xv = x.values.astype(float)
        basis = xv[:,1:]
        n,p = xv.shape
        r = self._group_size()
        groups = _build_groups((p-1)//r, r)
        names = list(map(str, quasi_dynamic_df.columns))
        initial = (np.asarray(intercept_values, dtype=float) if intercept_values is not None else
                   align_response_to_design(power_function_sample_df.reindex(columns=quasi_dynamic_df.columns),
                                            x.index).values.astype(float)[0,:])
        w = np.zeros((p,len(names)))
        w[0,:] = initial
        diagnostics, directions, programs = [], {}, {}
        for j,name in enumerate(names):
            own = groups[j+1]-1
            adjusted = y[:,j]-initial[j]
            support = self._select_lasso_cross_support(basis, adjusted, groups, j)
            cols = np.concatenate([own]+[groups[k]-1 for k in support])
            b = basis[:,cols]
            best, score = None, np.inf
            for direction in ("self_above_total", "self_below_total"):
                key = len(cols), direction
                if key not in programs:
                    programs[key] = _Direction(self,n,len(cols),len(own),direction)
                    self.templates_built += 1
                theta = programs[key].solve(b,adjusted,initial[j])
                if theta is None:
                    continue
                cand = np.zeros((p,1))
                cand[0,0],cand[1+cols,0] = initial[j],theta
                valid,_,diag = self._check_effect_constraints(xv,cand,groups,[name],[j])
                if self.enforce_effect_constraints and not valid:
                    continue
                err = float(np.sum((y[:,j]-xv@cand[:,0])**2))
                if err < score:
                    best,score = (cand[:,0],direction,diag[0]),err
            if best is None:
                raise ValueError(f"No feasible TIGER decomposition for target {name!r}.")
            w[:,j],directions[name],row = best
            diagnostics.append(row)
        rss = float(np.sum((y-xv@w)**2))
        df = int(np.sum(np.abs(w)>1e-10))
        count = n*len(names)
        bic = count*np.log(max(rss,1e-12*n*len(names))/max(count,1))+df*np.log(n)
        return dict(X_columns=x.columns,Y_columns=quasi_dynamic_df.columns,W=w,Xv_raw=xv,Y=y,
                    rss=rss,df=df,bic=bic,alpha=self.alpha,mix=self.mix,alpha_rows=[],
                    n=n,n_targets=len(names),effect_constraint_directions=directions,
                    effect_constraint_diagnostics=diagnostics)
