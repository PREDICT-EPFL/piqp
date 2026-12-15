// This file is part of PIQP.
//
// Copyright (c) 2024 EPFL
//
// This source code is licensed under the BSD 2-Clause License found in the
// LICENSE file in the root directory of this source tree.

#define PIQP_EIGEN_CHECK_MALLOC

#include "piqp/piqp.hpp"
#include "piqp/utils/io_utils.hpp"
#include "piqp/utils/random_utils.hpp"
#ifdef PIQP_HAS_BLASFEO
#include "piqp/sparse/multistage_kkt.hpp"
#endif

#include "gtest/gtest.h"

using T = double;
using I = int;

using namespace piqp;
using namespace piqp::sparse;

class BlocksparseStageKKTTest : public testing::TestWithParam<std::string> {};

template<typename KKT1, typename KKT2>
void test_solve_multiply(Data<T, I>& data, Settings<T> settings1, Settings<T> settings2, KKT1& kkt1, KKT2& kkt2)
{
    Variables<T> rhs;
    rhs.x = rand::vector_rand<T>(data.n);
    rhs.y = rand::vector_rand<T>(data.p);
    rhs.z_l = rand::vector_rand<T>(data.m);
    rhs.z_u = rand::vector_rand<T>(data.m);
    rhs.z_bl = rand::vector_rand<T>(data.n);
    rhs.z_bu = rand::vector_rand<T>(data.n);
    rhs.s_l = rand::vector_rand<T>(data.m);
    rhs.s_u = rand::vector_rand<T>(data.m);
    rhs.s_bl = rand::vector_rand<T>(data.n);
    rhs.s_bu = rand::vector_rand<T>(data.n);

    Variables<T> lhs_1;
    lhs_1.resize(data.n, data.p, data.m);

    Variables<T> lhs_2;
    lhs_2.resize(data.n, data.p, data.m);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt1.solve(data, settings1, rhs, lhs_1);
    kkt2.solve(data, settings2, rhs, lhs_2);
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_TRUE(lhs_1.x.isApprox(lhs_2.x, 1e-8));
    ASSERT_TRUE(lhs_1.y.isApprox(lhs_2.y, 1e-8));
    ASSERT_TRUE(lhs_1.z_bl.head(data.n_x_l).isApprox(lhs_2.z_bl.head(data.n_x_l), 1e-8));
    ASSERT_TRUE(lhs_1.z_bu.head(data.n_x_u).isApprox(lhs_2.z_bu.head(data.n_x_u), 1e-8));
    ASSERT_TRUE(lhs_1.s_bl.head(data.n_x_l).isApprox(lhs_2.s_bl.head(data.n_x_l), 1e-8));
    ASSERT_TRUE(lhs_1.s_bu.head(data.n_x_u).isApprox(lhs_2.s_bu.head(data.n_x_u), 1e-8));
    for (isize i = 0; i < data.n_h_l; i++)
    {
        Eigen::Index idx = data.h_l_idx(i);
        ASSERT_NEAR(lhs_1.z_l(idx), lhs_2.z_l(idx), 1e-8);
        ASSERT_NEAR(lhs_1.s_l(idx), lhs_2.s_l(idx), 1e-8);
    }
    for (isize i = 0; i < data.n_h_u; i++)
    {
        Eigen::Index idx = data.h_u_idx(i);
        ASSERT_NEAR(lhs_1.z_u(idx), lhs_2.z_u(idx), 1e-8);
        ASSERT_NEAR(lhs_1.s_u(idx), lhs_2.s_u(idx), 1e-8);
    }

    Variables<T> rhs_sol_1;
    rhs_sol_1.resize(data.n, data.p, data.m);

    Variables<T> rhs_sol_2;
    rhs_sol_2.resize(data.n, data.p, data.m);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt1.mul(data, lhs_1, rhs_sol_1);
    kkt2.mul(data, lhs_2, rhs_sol_2);
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_TRUE(rhs_sol_1.x.isApprox(rhs_sol_2.x, 1e-8));
    ASSERT_TRUE(rhs_sol_1.y.isApprox(rhs_sol_2.y, 1e-8));
    ASSERT_TRUE(rhs_sol_1.z_bl.head(data.n_x_l).isApprox(rhs_sol_2.z_bl.head(data.n_x_l), 1e-8));
    ASSERT_TRUE(rhs_sol_1.z_bu.head(data.n_x_u).isApprox(rhs_sol_2.z_bu.head(data.n_x_u), 1e-8));
    ASSERT_TRUE(rhs_sol_1.s_bl.head(data.n_x_l).isApprox(rhs_sol_2.s_bl.head(data.n_x_l), 1e-8));
    ASSERT_TRUE(rhs_sol_1.s_bu.head(data.n_x_u).isApprox(rhs_sol_2.s_bu.head(data.n_x_u), 1e-8));
    for (isize i = 0; i < data.n_h_l; i++)
    {
        Eigen::Index idx = data.h_l_idx(i);
        ASSERT_NEAR(rhs_sol_1.z_l(idx), rhs_sol_2.z_l(idx), 1e-8);
        ASSERT_NEAR(rhs_sol_1.s_l(idx), rhs_sol_2.s_l(idx), 1e-8);
    }
    for (isize i = 0; i < data.n_h_u; i++)
    {
        Eigen::Index idx = data.h_u_idx(i);
        ASSERT_NEAR(rhs_sol_1.z_u(idx), rhs_sol_2.z_u(idx), 1e-8);
        ASSERT_NEAR(rhs_sol_1.s_u(idx), rhs_sol_2.s_u(idx), 1e-8);
    }
}

TEST(BlocksparseStageKKTTest, UpdateData)
{
#ifndef PIQP_HAS_BLASFEO
    GTEST_SKIP() << "BLASFEO not available";
#endif
    isize dim = 10;
    isize n_eq = 8;
    isize n_ineq = 9;
    T sparsity_factor = 0.2;

    Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor);
    qp_model.x_l.setConstant(-std::numeric_limits<T>::infinity());
    qp_model.x_u.setConstant(std::numeric_limits<T>::infinity());
    Data<T, I> data(qp_model);

    Settings<T> settings_multistage;
    settings_multistage.kkt_solver = KKTSolver::sparse_multistage;

    Settings<T> settings_sparse;
    settings_sparse.kkt_solver = KKTSolver::sparse_ldlt;

    T rho = 0.9;
    T delta = 1.2;
    Variables<T> scaling; scaling.resize(dim, n_eq, n_ineq);
    scaling.s_l.setConstant(1);
    scaling.s_u.setConstant(1);
    scaling.s_bl.setConstant(1);
    scaling.s_bu.setConstant(1);
    scaling.z_l.setConstant(1);
    scaling.z_u.setConstant(1);
    scaling.z_bl.setConstant(1);
    scaling.z_bu.setConstant(1);

    KKTSystem<T, I, PIQP_SPARSE> kkt_multistage;
    kkt_multistage.init(data, settings_multistage);
    KKTSystem<T, I, PIQP_SPARSE> kkt_sparse;
    kkt_sparse.init(data, settings_sparse);
    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt_multistage.update_scalings_and_factor(data, settings_multistage, false, rho, delta, scaling);
    kkt_sparse.update_scalings_and_factor(data, settings_sparse, false, rho, delta, scaling);
    PIQP_EIGEN_MALLOC_ALLOWED();

    test_solve_multiply(data, settings_multistage, settings_sparse, kkt_multistage, kkt_sparse);

    // update data
    Eigen::Map<Vec<T>>(data.P_utri.valuePtr(), data.P_utri.nonZeros()) = rand::vector_rand<T>(data.P_utri.nonZeros());
    // ensure P_utri is positive semi-definite
    Mat<T> P_dense = data.P_utri.toDense();
    Vec<T> eig_h = P_dense.template selfadjointView<Eigen::Upper>().eigenvalues();
    T min_eig = eig_h.minCoeff();
    if (min_eig < 0) {
        for (int k = 0; k < dim; k++)
        {
            for (SparseMat<T, I>::InnerIterator it(data.P_utri, k); it; ++it)
            {
                if (it.row() == it.col()) {
                    it.valueRef() -= min_eig;
                }
            }
        }
    }
    Eigen::Map<Vec<T>>(data.AT.valuePtr(), data.AT.nonZeros()) = rand::vector_rand<T>(data.AT.nonZeros());
    Eigen::Map<Vec<T>>(data.GT.valuePtr(), data.GT.nonZeros()) = rand::vector_rand<T>(data.GT.nonZeros());
    int update_options = KKTUpdateOptions::KKT_UPDATE_P | KKTUpdateOptions::KKT_UPDATE_A | KKTUpdateOptions::KKT_UPDATE_G;

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt_multistage.update_data(data, update_options);
    kkt_multistage.update_scalings_and_factor(data, settings_multistage, false, rho, delta, scaling);
    kkt_sparse.update_data(data, update_options);
    kkt_sparse.update_scalings_and_factor(data, settings_sparse, false, rho, delta, scaling);
    PIQP_EIGEN_MALLOC_ALLOWED();

    test_solve_multiply(data, settings_multistage, settings_sparse, kkt_multistage, kkt_sparse);
}

// A long horizon: many stages coupled to their neighbours, plus a few global variables. Every row of A
// and G has to be assigned to its block, at setup and again after an update of the data.
TEST(BlocksparseStageKKTTest, LongHorizonUpdateData)
{
#ifndef PIQP_HAS_BLASFEO
    GTEST_SKIP() << "BLASFEO not available";
#endif
    const isize N = 2000;  // stages
    const isize nx = 3;    // variables per stage
    const isize ng = 2;    // global variables, last
    const isize n = N * nx + ng;

    std::vector<Eigen::Triplet<T, I>> P_trip, A_trip, G_trip;
    for (isize k = 0; k < N; k++) {
        for (isize i = 0; i < nx; i++) {
            isize r = k * nx + i;
            P_trip.emplace_back(r, r, 4);
            for (isize j = i + 1; j < nx; j++) P_trip.emplace_back(r, k * nx + j, rand::uniform_dist()(rand::gen()) - 0.5);
            if (k + 1 < N) P_trip.emplace_back(r, (k + 1) * nx + i, 0.5 * (rand::uniform_dist()(rand::gen()) - 0.5));
            P_trip.emplace_back(r, N * nx + (r % ng), 0.1 * (rand::uniform_dist()(rand::gen()) - 0.5));
        }
        if (k + 1 < N) {
            // dynamics: x_{k+1, i} = x_{k, i} + a x_{k, i+1}
            for (isize i = 0; i < nx; i++) {
                isize row = k * nx + i;
                A_trip.emplace_back(row, (k + 1) * nx + i, 1);
                A_trip.emplace_back(row, k * nx + i, -1);
                A_trip.emplace_back(row, k * nx + (i + 1) % nx, rand::uniform_dist()(rand::gen()) - 0.5);
            }
        }
        // two inequalities per stage, the second one also on a global variable
        G_trip.emplace_back(2 * k, k * nx, 1);
        G_trip.emplace_back(2 * k + 1, k * nx + 1, 1);
        G_trip.emplace_back(2 * k + 1, N * nx + (k % ng), 0.5);
    }
    for (isize i = 0; i < ng; i++) P_trip.emplace_back(N * nx + i, N * nx + i, 4);

    SparseMat<T, I> P(n, n), A((N - 1) * nx, n), G(2 * N, n);
    P.setFromTriplets(P_trip.begin(), P_trip.end());
    A.setFromTriplets(A_trip.begin(), A_trip.end());
    G.setFromTriplets(G_trip.begin(), G_trip.end());
    Vec<T> c = rand::vector_rand<T>(n);
    Vec<T> b = rand::vector_rand<T>(A.rows());
    Vec<T> h_l = Vec<T>::Constant(G.rows(), -1);
    Vec<T> h_u = Vec<T>::Constant(G.rows(), 1);
    Vec<T> x_l = Vec<T>::Constant(n, -std::numeric_limits<T>::infinity());
    Vec<T> x_u = Vec<T>::Constant(n, std::numeric_limits<T>::infinity());
    Model<T, I> qp_model(P, c, A, b, G, h_l, h_u, x_l, x_u);
    Data<T, I> data(qp_model);

    Settings<T> settings_multistage;
    settings_multistage.kkt_solver = KKTSolver::sparse_multistage;
    Settings<T> settings_sparse;
    settings_sparse.kkt_solver = KKTSolver::sparse_ldlt;

    T rho = 0.9;
    T delta = 1.2;
    Variables<T> scaling; scaling.resize(data.n, data.p, data.m);
    scaling.s_l.setConstant(1);
    scaling.s_u.setConstant(1);
    scaling.s_bl.setConstant(1);
    scaling.s_bu.setConstant(1);
    scaling.z_l.setConstant(1);
    scaling.z_u.setConstant(1);
    scaling.z_bl.setConstant(1);
    scaling.z_bu.setConstant(1);

    KKTSystem<T, I, PIQP_SPARSE> kkt_multistage;
    kkt_multistage.init(data, settings_multistage);
    KKTSystem<T, I, PIQP_SPARSE> kkt_sparse;
    kkt_sparse.init(data, settings_sparse);
    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt_multistage.update_scalings_and_factor(data, settings_multistage, false, rho, delta, scaling);
    kkt_sparse.update_scalings_and_factor(data, settings_sparse, false, rho, delta, scaling);
    PIQP_EIGEN_MALLOC_ALLOWED();

    test_solve_multiply(data, settings_multistage, settings_sparse, kkt_multistage, kkt_sparse);

    // new values in the same pattern; P stays diagonally dominant
    Eigen::Map<Vec<T>>(data.AT.valuePtr(), data.AT.nonZeros()) = rand::vector_rand<T>(data.AT.nonZeros());
    Eigen::Map<Vec<T>>(data.GT.valuePtr(), data.GT.nonZeros()) = rand::vector_rand<T>(data.GT.nonZeros());
    data.P_utri *= T(1.5);
    int update_options = KKTUpdateOptions::KKT_UPDATE_P | KKTUpdateOptions::KKT_UPDATE_A | KKTUpdateOptions::KKT_UPDATE_G;

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt_multistage.update_data(data, update_options);
    kkt_multistage.update_scalings_and_factor(data, settings_multistage, false, rho, delta, scaling);
    kkt_sparse.update_data(data, update_options);
    kkt_sparse.update_scalings_and_factor(data, settings_sparse, false, rho, delta, scaling);
    PIQP_EIGEN_MALLOC_ALLOWED();

    test_solve_multiply(data, settings_multistage, settings_sparse, kkt_multistage, kkt_sparse);
}

#ifdef PIQP_HAS_BLASFEO
class MultistageKKTPatternTester : public MultistageKKT<T, I>
{
public:
    using Base = MultistageKKT<T, I>;
    using typename Base::RowPattern;
    using Base::condensed_pattern;

    explicit MultistageKKTPatternTester(const Data<T, I>& data) : Base(data) {}

    // sparsity pattern of P + I + A^T A + G^T G by explicitly forming A^T A and G^T G
    static RowPattern condensed_pattern_reference(const Data<T, I>& data)
    {
        SparseMat<T, I> P_ltri = data.P_utri.transpose();
        SparseMat<T, I> identity(data.n, data.n);
        identity.setIdentity();
        SparseMat<T, I> AtA = (data.AT * data.AT.transpose()).template triangularView<Eigen::Lower>();
        SparseMat<T, I> GtG = (data.GT * data.GT.transpose()).template triangularView<Eigen::Lower>();
        SparseMat<T, I> C = P_ltri + identity + AtA + GtG;
        C.makeCompressed();

        // C is lower triangular and stored in column major,
        // thus, column i of C corresponds to row i of the upper triangular matrix
        RowPattern pattern;
        pattern.outer = Eigen::Map<Vec<I>>(C.outerIndexPtr(), C.outerSize() + 1);
        pattern.inner = Eigen::Map<Vec<I>>(C.innerIndexPtr(), C.nonZeros());
        return pattern;
    }

    std::vector<BlockInfo<I>> block_info_from(const RowPattern& pattern)
    {
        this->extract_arrow_structure(pattern);
        return this->block_info;
    }
};

// the block structure has to be the same as with the full pattern of P + I + A^T A + G^T G
void expect_same_block_structure(const Model<T, I>& model)
{
    Data<T, I> data(model);
    MultistageKKTPatternTester kkt(data);

    MultistageKKTPatternTester::RowPattern pattern = MultistageKKTPatternTester::condensed_pattern(data);
    MultistageKKTPatternTester::RowPattern pattern_ref = MultistageKKTPatternTester::condensed_pattern_reference(data);

    // the pattern has to be a subset of the full pattern
    ASSERT_EQ(pattern.outer.rows(), pattern_ref.outer.rows());
    for (Eigen::Index i = 0; i < data.n; i++)
    {
        const I* row_ref = pattern_ref.inner.data();
        const I* row = pattern.inner.data();
        ASSERT_TRUE(std::includes(row_ref + pattern_ref.outer[i], row_ref + pattern_ref.outer[i + 1],
                                  row + pattern.outer[i], row + pattern.outer[i + 1]));
    }

    std::vector<BlockInfo<I>> blocks = kkt.block_info_from(pattern);
    std::vector<BlockInfo<I>> blocks_ref = kkt.block_info_from(pattern_ref);
    ASSERT_EQ(blocks.size(), blocks_ref.size());
    for (std::size_t i = 0; i < blocks.size(); i++)
    {
        SCOPED_TRACE(i);
        EXPECT_EQ(blocks[i].start, blocks_ref[i].start);
        EXPECT_EQ(blocks[i].diag_size, blocks_ref[i].diag_size);
        EXPECT_EQ(blocks[i].off_diag_size, blocks_ref[i].off_diag_size);
    }
}

// random banded problem with optional global variables at the end
// and an optional inequality constraint which depends on all variables
Model<T, I> random_banded_model(isize n, isize p, isize m, isize max_width, isize n_global, bool dense_row)
{
    std::mt19937& gen = rand::gen();
    auto uniform_int = [&](isize lo, isize hi) { return std::uniform_int_distribution<isize>(lo, hi)(gen); };
    auto coin = [&](double prob) { return rand::uniform_dist()(gen) < prob; };

    std::vector<Eigen::Triplet<T, I>> P_trip, A_trip, G_trip;
    for (isize i = 0; i < n; i++) {
        P_trip.emplace_back(I(i), I(i), T(1));
        isize w = uniform_int(0, max_width);
        for (isize j = i + 1; j <= (std::min)(i + w, n - 1); j++) {
            if (coin(0.5)) P_trip.emplace_back(I(i), I(j), T(0.1));
        }
        if (n_global > 0 && coin(0.1)) P_trip.emplace_back(I(i), I(n - 1 - uniform_int(0, n_global - 1)), T(0.1));
    }
    auto add_constraints = [&](std::vector<Eigen::Triplet<T, I>>& trip, isize rows) {
        for (isize r = 0; r < rows; r++) {
            isize lo = uniform_int(0, n - 1);
            isize hi = (std::min)(lo + uniform_int(0, max_width), n - 1);
            trip.emplace_back(I(r), I(lo), T(1));
            for (isize j = lo + 1; j <= hi; j++) {
                if (coin(0.5)) trip.emplace_back(I(r), I(j), T(1));
            }
            if (n_global > 0 && coin(0.2)) trip.emplace_back(I(r), I(n - 1 - uniform_int(0, n_global - 1)), T(1));
        }
    };
    add_constraints(A_trip, p);
    add_constraints(G_trip, m);
    if (dense_row) {
        for (isize j = 0; j < n; j++) G_trip.emplace_back(I(m), I(j), T(1));
        m++;
    }

    SparseMat<T, I> P(n, n), A(p, n), G(m, n);
    P.setFromTriplets(P_trip.begin(), P_trip.end());
    A.setFromTriplets(A_trip.begin(), A_trip.end());
    G.setFromTriplets(G_trip.begin(), G_trip.end());
    Vec<T> inf = Vec<T>::Constant(n, std::numeric_limits<T>::infinity());
    return Model<T, I>(P, Vec<T>::Zero(n), A, Vec<T>::Zero(p), G, Vec<T>::Constant(m, -1), Vec<T>::Constant(m, 1), -inf, inf);
}

#endif

TEST(BlocksparseStageKKTTest, ReducedPatternSameBlocksRandom)
{
#ifndef PIQP_HAS_BLASFEO
    GTEST_SKIP() << "BLASFEO not available";
#else
    for (int seed = 0; seed < 200; seed++)
    {
        SCOPED_TRACE(seed);
        rand::seed(unsigned(seed));
        isize n = 20 + seed % 80;
        isize max_width = 1 + seed % 12;
        isize n_global = seed % 4;
        bool dense_row = seed % 7 == 0;
        expect_same_block_structure(random_banded_model(n, n / 2, n, max_width, n_global, dense_row));
        if (HasFatalFailure()) return;
    }
#endif
}

TEST_P(BlocksparseStageKKTTest, ReducedPatternSameBlocks)
{
#ifndef PIQP_HAS_BLASFEO
    GTEST_SKIP() << "BLASFEO not available";
#else
    expect_same_block_structure(load_sparse_model<T, I>("data/" + GetParam() + ".mat"));
#endif
}

TEST_P(BlocksparseStageKKTTest, FactorizeSolveSQP)
{
#ifndef PIQP_HAS_BLASFEO
    GTEST_SKIP() << "BLASFEO not available";
#endif
    std::string path = "data/" + GetParam() + ".mat";
    Model<T, I> model = load_sparse_model<T, I>(path);
    Data<T, I> data(model);

    Settings<T> settings_multistage;
    settings_multistage.kkt_solver = KKTSolver::sparse_multistage;

#ifdef PIQP_HAS_OPENMP
    Settings<T> settings_multistage_parallel;
    settings_multistage_parallel.kkt_solver = KKTSolver::sparse_multistage_parallel;
#endif

    Settings<T> settings_sparse;
    settings_sparse.kkt_solver = KKTSolver::sparse_ldlt;

    T rho = 0.9;
    T delta = 1.2;
    Variables<T> scaling; scaling.resize(data.n, data.p, data.m);
    scaling.s_l.setConstant(1);
    scaling.s_u.setConstant(1);
    scaling.s_bl.setConstant(1);
    scaling.s_bu.setConstant(1);
    scaling.z_l.setConstant(1);
    scaling.z_u.setConstant(1);
    scaling.z_bl.setConstant(1);
    scaling.z_bu.setConstant(1);

    KKTSystem<T, I, PIQP_SPARSE> kkt_multistage;
    kkt_multistage.init(data, settings_multistage);
#ifdef PIQP_HAS_OPENMP
    KKTSystem<T, I, PIQP_SPARSE> kkt_multistage_parallel;
    kkt_multistage_parallel.init(data, settings_multistage_parallel);
#endif
    KKTSystem<T, I, PIQP_SPARSE> kkt_sparse;
    kkt_sparse.init(data, settings_sparse);
    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    kkt_multistage.update_scalings_and_factor(data, settings_multistage, false, rho, delta, scaling);
#ifdef PIQP_HAS_OPENMP
    kkt_multistage_parallel.update_scalings_and_factor(data, settings_multistage_parallel, false, rho, delta, scaling);
#endif
    kkt_sparse.update_scalings_and_factor(data, settings_sparse, false, rho, delta, scaling);
    PIQP_EIGEN_MALLOC_ALLOWED();

#ifdef PIQP_HAS_OPENMP
    test_solve_multiply(data, settings_multistage_parallel, settings_sparse, kkt_multistage_parallel, kkt_sparse);
#endif
    test_solve_multiply(data, settings_multistage, settings_sparse, kkt_multistage, kkt_sparse);
}

TEST(BlocksparseStageKKTTest, SolveIllConditionedQP)
{
#ifndef PIQP_HAS_BLASFEO
    GTEST_SKIP() << "BLASFEO not available";
#endif
    for (const std::string name : {"robot_arm_sqp", "robot_arm_sqp_no_global"})
    {
        SCOPED_TRACE(name);
        Model<T, I> model = load_sparse_model<T, I>("data/" + name + ".mat");

        SparseSolver<T, I> solver;
        solver.settings().kkt_solver = KKTSolver::sparse_multistage;
        solver.setup(model.P, model.c, model.A, model.b, model.G, model.h_l, model.h_u, model.x_l, model.x_u);

        ASSERT_EQ(solver.solve(), Status::PIQP_SOLVED);
    }
}

INSTANTIATE_TEST_SUITE_P(FromFolder, BlocksparseStageKKTTest,
                         ::testing::Values("small_sparse_dual_inf", "small_dense", "scenario_mpc_small",
                                           "scenario_mpc", "chain_mass_sqp", "robot_arm_sqp",
                                           "robot_arm_sqp_constr_perm", "robot_arm_sqp_no_global"));
