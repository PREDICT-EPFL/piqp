// This file is part of PIQP.
//
// Copyright (c) 2023 EPFL
// Copyright (c) 2022 INRIA
//
// This source code is licensed under the BSD 2-Clause License found in the
// LICENSE file in the root directory of this source tree.

#define PIQP_EIGEN_CHECK_MALLOC

#include "piqp/piqp.hpp"
#include "piqp/sparse/ldlt.hpp"
#include "piqp/sparse/ldlt.tpp"
#include "piqp/utils/random_utils.hpp"

#include <algorithm>
#include <random>
#include <vector>

#include "gtest/gtest.h"

using namespace piqp;
using namespace piqp::sparse;

using T = double;
using I = int;

TEST(SparseLDLT, Symbolic)
{
    isize dim = 10;
    T sparsity_factor = 0.5;

    SparseMat<T, I> P = rand::sparse_positive_definite_upper_triangular_rand<T, I>(dim, sparsity_factor);

    LDLt<T, I> ldlt;
    ldlt.factorize_symbolic_upper_triangular(P);
}

TEST(SparseLDLT, Numeric)
{
    isize dim = 10;
    T sparsity_factor = 0.5;

    SparseMat<T, I> P = rand::sparse_positive_definite_upper_triangular_rand<T, I>(dim, sparsity_factor);

    LDLt<T, I> ldlt;
    ldlt.factorize_symbolic_upper_triangular(P);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    isize n = ldlt.factorize_numeric_upper_triangular(P);
    PIQP_EIGEN_MALLOC_ALLOWED();

    EXPECT_EQ(dim, n);
}

TEST(SparseLDLT, Solve)
{
    isize dim = 10;
    T sparsity_factor = 0.5;

    SparseMat<T, I> P = rand::sparse_positive_definite_upper_triangular_rand<T, I>(dim, sparsity_factor);

    LDLt<T, I> ldlt;
    ldlt.factorize_symbolic_upper_triangular(P);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    isize n = ldlt.factorize_numeric_upper_triangular(P);
    PIQP_EIGEN_MALLOC_ALLOWED();

    EXPECT_EQ(dim, n);

    Vec<T> b = rand::vector_rand<T>(dim);
    Vec<T> x = b;

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    ldlt.solve_inplace(x);
    PIQP_EIGEN_MALLOC_ALLOWED();

    SparseMat<T, I> PT = P.transpose();
    SparseMat<T, I> P_full = P + PT;
    P_full.diagonal().array() -= P.diagonal().array();

    EXPECT_TRUE(b.isApprox(P_full * x, 1e-8));
}

namespace
{

template<typename Scalar, typename Index>
void verify_triangular_solves(const LDLt<Scalar, Index>& ldlt_const, const Vec<Scalar>& rhs, Scalar tol)
{
    LDLt<Scalar, Index> ldlt = ldlt_const;
    isize n = rhs.rows();

    // Forward solve: (L + I) x = rhs
    Vec<Scalar> x = rhs;
    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    ldlt.lsolve(x);
    PIQP_EIGEN_MALLOC_ALLOWED();

    Vec<Scalar> lhs_l = x;
    for (isize j = 0; j < n; j++)
    {
        for (isize p = ldlt.L_cols[j]; p < ldlt.L_cols[j + 1]; p++)
        {
            lhs_l[ldlt.L_ind[p]] += ldlt.L_vals[p] * x[j];
        }
    }
    EXPECT_TRUE(lhs_l.isApprox(rhs, tol));

    // Backward solve: (L + I)^T y = rhs
    Vec<Scalar> y = rhs;
    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    ldlt.ltsolve(y);
    PIQP_EIGEN_MALLOC_ALLOWED();

    Vec<Scalar> lhs_lt = y;
    for (isize j = 0; j < n; j++)
    {
        for (isize p = ldlt.L_cols[j]; p < ldlt.L_cols[j + 1]; p++)
        {
            lhs_lt[j] += ldlt.L_vals[p] * y[ldlt.L_ind[p]];
        }
    }
    EXPECT_TRUE(lhs_lt.isApprox(rhs, tol));
}

template<typename Scalar, typename Index>
void test_random_triangular(isize n, isize max_col_nnz, Scalar val_scale, Scalar tol, unsigned int seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> vdist(-static_cast<double>(val_scale), static_cast<double>(val_scale));
    std::uniform_real_distribution<double> rdist(-1.0, 1.0);

    LDLt<Scalar, Index> ldlt;
    ldlt.L_cols.resize(n + 1);
    std::vector<Index> ind;
    std::vector<Scalar> vals;

    for (isize j = 0; j < n; j++)
    {
        ldlt.L_cols[j] = static_cast<Index>(ind.size());
        isize avail = n - 1 - j;
        if (avail <= 0) continue;
        // Leave every 5th column empty to exercise empty-column handling alongside dense columns.
        if (j % 5 == 2) continue;
        isize count = std::min(avail, max_col_nnz);
        std::vector<Index> pool(static_cast<usize>(avail));
        for (isize k = 0; k < avail; k++) pool[static_cast<usize>(k)] = static_cast<Index>(j + 1 + k);
        std::shuffle(pool.begin(), pool.end(), rng);
        pool.resize(static_cast<usize>(count));
        std::sort(pool.begin(), pool.end());
        for (Index r : pool)
        {
            ind.push_back(r);
            vals.push_back(static_cast<Scalar>(vdist(rng)));
        }
    }
    ldlt.L_cols[n] = static_cast<Index>(ind.size());
    ldlt.L_ind.resize(static_cast<isize>(ind.size()));
    ldlt.L_vals.resize(static_cast<isize>(vals.size()));
    for (isize p = 0; p < static_cast<isize>(ind.size()); p++)
    {
        ldlt.L_ind[p] = ind[static_cast<usize>(p)];
        ldlt.L_vals[p] = vals[static_cast<usize>(p)];
    }

    Vec<Scalar> rhs(n);
    for (isize i = 0; i < n; i++) rhs[i] = static_cast<Scalar>(rdist(rng));
    verify_triangular_solves(ldlt, rhs, tol);
}

} // namespace

TEST(SparseLDLT, SolveEmptyColumnsAndLengths0To33)
{
    std::mt19937 rng(12345u);
    std::uniform_real_distribution<double> vdist(-0.25, 0.25);
    std::uniform_real_distribution<double> rdist(-1.0, 1.0);

    // All-empty factor (nnz == 0)
    {
        LDLt<double, int> ldlt;
        ldlt.L_cols = Vec<int>::Zero(9);
        ldlt.L_ind.resize(0);
        ldlt.L_vals.resize(0);
        Vec<double> rhs(8);
        for (isize i = 0; i < 8; i++) rhs[i] = rdist(rng);
        verify_triangular_solves(ldlt, rhs, 1e-12);
    }

    // Exact column lengths 0..33 (exercises empty, <4, ==4, and all 4k+{0,1,2,3} remainders)
    for (isize len = 0; len <= 33; len++)
    {
        isize n = len + 1;
        LDLt<double, int> ldlt;
        ldlt.L_cols = Vec<int>::Constant(n + 1, static_cast<int>(len));
        ldlt.L_cols[0] = 0;
        ldlt.L_ind.resize(len);
        ldlt.L_vals.resize(len);
        for (isize k = 0; k < len; k++)
        {
            ldlt.L_ind[k] = static_cast<int>(k + 1);
            ldlt.L_vals[k] = vdist(rng);
        }
        Vec<double> rhs(n);
        for (isize i = 0; i < n; i++) rhs[i] = rdist(rng);
        verify_triangular_solves(ldlt, rhs, 1e-12);
    }
}

TEST(SparseLDLT, SolveRandomSparseTriangularDoubleAndFloat)
{
    test_random_triangular<double, int>(1, 0, 0.1, 1e-12, 101u);
    test_random_triangular<double, int>(15, 7, 0.08, 1e-11, 102u);
    test_random_triangular<double, int>(64, 17, 0.03, 1e-11, 103u);
    test_random_triangular<double, int>(128, 33, 0.015, 1e-11, 104u);

    test_random_triangular<float, int>(1, 0, 0.1f, 1e-5f, 201u);
    test_random_triangular<float, int>(15, 7, 0.08f, 1e-4f, 202u);
    test_random_triangular<float, int>(64, 17, 0.03f, 1e-4f, 203u);
}

TEST(SparseLDLT, SolveLargerSPD)
{
    isize dim = 80;
    T sparsity_factor = 0.25;

    SparseMat<T, I> P = rand::sparse_positive_definite_upper_triangular_rand<T, I>(dim, sparsity_factor);

    LDLt<T, I> ldlt;
    ldlt.factorize_symbolic_upper_triangular(P);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    isize n = ldlt.factorize_numeric_upper_triangular(P);
    PIQP_EIGEN_MALLOC_ALLOWED();

    EXPECT_EQ(dim, n);

    Vec<T> b = rand::vector_rand<T>(dim);
    Vec<T> x = b;

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    ldlt.solve_inplace(x);
    PIQP_EIGEN_MALLOC_ALLOWED();

    SparseMat<T, I> PT = P.transpose();
    SparseMat<T, I> P_full = P + PT;
    P_full.diagonal().array() -= P.diagonal().array();

    EXPECT_TRUE(b.isApprox(P_full * x, 1e-8));
}

