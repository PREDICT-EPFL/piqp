// This file is part of PIQP.
//
// Copyright (c) 2024 EPFL
// Copyright (c) 2005-2022 by Timothy A. Davis.
//
// This source code is licensed under the BSD 2-Clause License found in the
// LICENSE file in the root directory of this source tree.

#ifndef PIQP_SPARSE_LDLT_TPP
#define PIQP_SPARSE_LDLT_TPP

#include "piqp/sparse/ldlt.hpp"
#include "piqp/utils/tracy.hpp"

namespace piqp
{

namespace sparse
{

template<typename T, typename I>
void LDLt<T, I>::factorize_symbolic_upper_triangular(const SparseMat<T, I>& A)
{
    // reimplementation of LDL_symbolic in
    // https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/stable/LDL/Source/ldl.c
    // see LDL_License.txt for license
    // we assume A has only the upper triangular part stored which simplifies the code from the original

    PIQP_TRACY_ZoneScopedN("piqp::LDLt::factorize_symbolic_upper_triangular");

    static_assert(!SparseMat<T, I>::IsRowMajor, "A has to be column major!");
    eigen_assert(A.rows() == A.cols() && "A has to be quadratic!");

    const isize n = A.rows();
    const Eigen::Map<const Vec<I>> Ap(A.outerIndexPtr(), A.outerSize() + 1);
    const Eigen::Map<const Vec<I>> Ai(A.innerIndexPtr(), A.nonZeros());

    etree.resize(n);
    L_cols.resize(n + 1);
    L_nnz.resize(n);

    D.resize(n);
    D_inv.resize(n);

    work.flag.resize(n);
    work.pattern.resize(n);
    work.y.resize(n);

    for (isize k = 0; k < n; k++)
    {
        /* L(k,:) pattern: all nodes reachable in etree from nz in A(0:k-1,k) */
        etree[k] = -1;                   /* parent of k is not yet known */
        work.flag[k] = I(k);              /* mark node k as visited */
        L_nnz[k] = 0;                    /* count of nonzeros in column k of L */
        isize p2 = Ap[k + 1];
        for (isize p = Ap[k]; p < p2; p++)
        {
            /* A (i,k) is nonzero (original or permuted A) */
            isize i = Ai[p];
            /* follow path from i to root of etree, stop at flagged node */
            for (; work.flag[i] != k; i = etree[i])
            {
                /* find parent of i if not yet determined */
                if (etree[i] == -1) etree[i] = I(k);
                L_nnz[i]++;         /* L (k,i) is nonzero */
                work.flag[i] = I(k); /* mark i as visited */
            }
        }
    }
    /* construct Lp index array from Lnz column counts */
    L_cols[0] = 0;
    for (isize k = 0; k < n; k++)
    {
        L_cols[k + 1] = L_cols[k] + L_nnz[k];
    }

    L_ind.resize(L_cols[n]);
    L_vals.resize(L_cols[n]);
}

template<typename T, typename I>
isize LDLt<T, I>::factorize_numeric_upper_triangular(const SparseMat<T, I>& A)
{
    // reimplementation of LDL_numeric in
    // https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/stable/LDL/Source/ldl.c
    // see LDL_License.txt for license
    // we assume A has only the upper triangular part stored which simplifies the code from the original
    // additionally we assume that there are no duplicate entries present

    PIQP_TRACY_ZoneScopedN("piqp::LDLt::factorize_numeric_upper_triangular");

    const isize n = A.rows();
    const Eigen::Map<const Vec<I>> Ap(A.outerIndexPtr(), A.outerSize() + 1);
    const Eigen::Map<const Vec<I>> Ai(A.innerIndexPtr(), A.nonZeros());
    const Eigen::Map<const Vec<T>> Ax(A.valuePtr(), A.nonZeros());

    static_assert(!SparseMat<T, I>::IsRowMajor, "A has to be column major!");
    eigen_assert(n == L_cols.rows() - 1 && "symbolic factorization does not match!");

    for (isize k = 0 ; k < n; k++)
    {
        /* compute nonzero Pattern of kth row of L, in topological order */
        work.y[k] = 0.0;                   /* Y(0:k) is now all zero */
        isize top = n;                     /* stack for pattern is empty */
        work.flag[k] = I(k);                /* mark node k as visited */
        L_nnz[k] = 0;                      /* count of nonzeros in column k of L */
        isize p2 = Ap[k + 1];
        for (isize p = Ap[k]; p < p2; p++)
        {
            isize i = Ai[p]; /* get A(i,k) */
            work.y[i] = Ax[p];  /* scatter A(i,k) into Y */
            isize len;
            for (len = 0; work.flag[i] != k; i = etree[i])
            {
                work.pattern[len++] = I(i); /* L(k,i) is nonzero */
                work.flag[i] = I(k);         /* mark i as visited */
            }
            while (len > 0) work.pattern[--top] = work.pattern[--len];
        }
        /* compute numerical values kth row of L (a sparse triangular solve) */
        D[k] = work.y[k]; /* get D(k,k) and clear Y(k) */
        work.y[k] = 0.0;
        for (; top < n ; top++)
        {
            isize i = work.pattern[top]; /* Pattern[top:n-1] is pattern of L(k,:) */
            T yi = work.y[i];            /* get and clear Y(i) */
            work.y[i] = 0.0;
            p2 = L_cols[i] + L_nnz[i];
            isize p;
            for (p = L_cols[i]; p < p2; p++)
            {
                // force compiler to not use fma instruction
                T tmp = L_vals[p] * yi;
                work.y[L_ind[p]] -= tmp;
            }
            T l_ki = yi / D[i]; /* the nonzero entry L(k,i) */
            // force compiler to not use fma instruction
            T tmp = l_ki * yi;
            D[k] -= tmp;
            L_ind[p] = I(k);    /* store L(k,i) in column form of L */
            L_vals[p] = l_ki;
            L_nnz[i]++;         /* increment count of nonzeros in col i */
        }
        if (D[k] == 0.0) return k;     /* failure, D(k,k) is zero */
    }

    D_inv.array() = D.array().inverse();

    return n; /* success, diagonal of D is all nonzero */
}

template<typename T, typename I>
void LDLt<T, I>::lsolve(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::lsolve");

    isize n = x.rows();
    eigen_assert(n == L_cols.rows() - 1 && "vector dimension missmatch!");
    const I* L_cols_ptr = L_cols.data();
    const I* L_ind_ptr = L_ind.data();
    const T* L_vals_ptr = L_vals.data();
    T* x_ptr = x.data();

    for (isize j = 0; j < n; j++)
    {
        isize p = L_cols_ptr[j];
        isize p2 = L_cols_ptr[j + 1];
        if (p < p2)
        {
            const T xj = x_ptr[j];
            for (; p < p2; p++)
            {
                x_ptr[L_ind_ptr[p]] -= L_vals_ptr[p] * xj;
            }
        }
    }
}

template<typename T, typename I>
void LDLt<T, I>::dsolve(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::dsolve");

    PIQP_MAYBE_UNUSED isize n = x.rows();
    eigen_assert(n == D_inv.rows() && "vector dimension missmatch!");
    x.array() *= D_inv.array();
}

template<typename T, typename I>
void LDLt<T, I>::ltsolve(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::ltsolve");

    isize n = x.rows();
    eigen_assert(n == L_cols.rows() - 1 && "vector dimension missmatch!");
    const I* L_cols_ptr = L_cols.data();
    const I* L_ind_ptr = L_ind.data();
    const T* L_vals_ptr = L_vals.data();
    T* x_ptr = x.data();

    for (isize j = n - 1; j >= 0; j--)
    {
        isize p = L_cols_ptr[j];
        isize p2 = L_cols_ptr[j + 1];
        if (p < p2)
        {
            T acc = x_ptr[j];
            if (p2 - p >= 4)
            {
                T s0 = T(0);
                T s1 = T(0);
                T s2 = T(0);
                T s3 = T(0);
                isize p_end4 = p2 - 3;
                for (; p < p_end4; p += 4)
                {
                    s0 += L_vals_ptr[p] * x_ptr[L_ind_ptr[p]];
                    s1 += L_vals_ptr[p + 1] * x_ptr[L_ind_ptr[p + 1]];
                    s2 += L_vals_ptr[p + 2] * x_ptr[L_ind_ptr[p + 2]];
                    s3 += L_vals_ptr[p + 3] * x_ptr[L_ind_ptr[p + 3]];
                }
                acc -= (s0 + s1) + (s2 + s3);
            }
            for (; p < p2; p++)
            {
                acc -= L_vals_ptr[p] * x_ptr[L_ind_ptr[p]];
            }
            x_ptr[j] = acc;
        }
    }
}

template<typename T, typename I>
void LDLt<T, I>::solve_inplace(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::solve_inplace");
    lsolve(x);
    dsolve(x);
    ltsolve(x);
}

} // namespace sparse

} // namespace piqp

#endif //PIQP_SPARSE_LDLT_TPP
