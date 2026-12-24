// This file is part of PIQP.
//
// Copyright (c) 2023 EPFL
// Copyright (c) 2022 INRIA
//
// This source code is licensed under the BSD 2-Clause License found in the
// LICENSE file in the root directory of this source tree.

#define PIQP_EIGEN_CHECK_MALLOC

#include "piqp/piqp.hpp"
#include "piqp/utils/random_utils.hpp"

#include "gtest/gtest.h"
#include "utils.hpp"

using namespace piqp;

using T = double;
using I = int;

class SparseSolverTest : public testing::TestWithParam<KKTSolver>
{
protected:
    void SetUp() override
    {
#ifndef PIQP_HAS_BLASFEO
        if (GetParam() == KKTSolver::sparse_multistage)
        {
            GTEST_SKIP() << "BLASFEO not available";
        }
#endif
    }
};

/*
 * first QP:
 * min 3 x1^2 + 2 x2^2 - x1 - 4 x2
 * s.t. -1 <= x <= 1, x1 = 2 x2
 *
 * second QP:
 * min 4 x1^2 + 2 x2^2 - x1 - 4 x2
 * s.t. -1 <= x <= 2, x1 = 3 x2
*/
TEST_P(SparseSolverTest, SimpleQPWithUpdate)
{
    SparseMat<T, I> P(2, 2);
    P.insert(0, 0) = 6;
    P.insert(1, 1) = 4;
    P.makeCompressed();
    Vec<T> c(2); c << -1, -4;

    SparseMat<T, I> A(1, 2);
    A.insert(0, 0) = 1;
    A.insert(0, 1) = -2;
    A.makeCompressed();
    Vec<T> b(1); b << 0;

    SparseMat<T, I> G(3, 2);
    G.insert(0, 0) = 1;
    G.insert(1, 0) = 1;
    G.insert(2, 0) = 1;
    G.makeCompressed();
    Vec<T> h_l(3); h_l << -1, -std::numeric_limits<T>::infinity(), -2;
    Vec<T> h_u(3); h_u << std::numeric_limits<T>::infinity(), 1, 2;

    Vec<T> x_l(2); x_l << -std::numeric_limits<T>::infinity(), -1;
    Vec<T> x_u(2); x_u << std::numeric_limits<T>::infinity(), 1;

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.settings().verbose = true;
    solver.setup(P, c, A, b, G, h_l, h_u, x_l, x_u);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status = solver.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_SOLVED);
    ASSERT_NEAR(solver.result().x(0), 0.4285714, 1e-6);
    ASSERT_NEAR(solver.result().x(1), 0.2142857, 1e-6);
    ASSERT_NEAR(solver.result().y(0), -1.5714286, 1e-6);
    ASSERT_NEAR(solver.result().z_l(0), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_l(1), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_l(2), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_u(0), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_u(1), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_u(2), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_bl(0), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_bl(1), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_bu(0), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_bu(1), 0, 1e-6);

    P.coeffRef(0, 0) = 8;
    A.coeffRef(0, 1) = -3;
    h_u(0) = 2;
    x_u(1) = 2;

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    solver.update(P, c, A, b, nullopt, nullopt, h_u, nullopt, x_u);
    PIQP_EIGEN_MALLOC_ALLOWED();

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    status = solver.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_SOLVED);
    ASSERT_NEAR(solver.result().x(0), 0.2763157, 1e-6);
    ASSERT_NEAR(solver.result().x(1), 0.0921056, 1e-6);
    ASSERT_NEAR(solver.result().y(0), -1.2105263, 1e-6);
    ASSERT_NEAR(solver.result().z_l(0), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_l(1), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_l(2), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_u(0), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_u(1), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_u(2), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_bl(0), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_bl(1), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_bu(0), 0, 1e-6);
    ASSERT_NEAR(solver.result().z_bu(1), 0, 1e-6);
}

/*
 * min 3 x1^2 + 2 x2^2 - x1 - 4 x2
 * s.t. -1 <= x1 <= 0, 1 <= x2 <= 2,  x1 = 2 x2
*/
TEST_P(SparseSolverTest, PrimalInfeasibleQP)
{
    SparseMat<T, I> P(2, 2);
    P.insert(0, 0) = 6;
    P.insert(1, 1) = 4;
    P.makeCompressed();
    Vec<T> c(2); c << -1, -4;

    SparseMat<T, I> A(1, 2);
    A.insert(0, 0) = 1;
    A.insert(0, 1) = -2;
    A.makeCompressed();
    Vec<T> b(1); b << 0;

    SparseMat<T, I> G(4, 2);
    G.insert(0, 0) = 1;
    G.insert(1, 1) = 1;
    G.insert(2, 0) = -1;
    G.insert(3, 1) = -1;
    G.makeCompressed();
    Vec<T> h(4); h << 0, 2, 1, -1;

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.settings().verbose = true;
    solver.setup(P, c, A, b, G, nullopt, h, nullopt, nullopt);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status = solver.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_PRIMAL_INFEASIBLE);
}

/*
 * min -x1 - x2
 * s.t. 0 <= x
*/
TEST_P(SparseSolverTest, DualInfeasibleQP)
{
    SparseMat<T, I> P(2, 2);
    P.setZero();
    Vec<T> c(2); c << -1, -1;

    SparseMat<T, I> A(0, 2);
    Vec<T> b(0);

    SparseMat<T, I> G(2, 2);
    G.insert(0, 0) = -1;
    G.insert(1, 1) = -1;
    G.makeCompressed();
    Vec<T> h(2); h << 0, 0;

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.settings().verbose = true;
    solver.setup(P, c, A, b, G, nullopt, h, nullopt, nullopt);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status = solver.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_DUAL_INFEASIBLE);
}

//TEST_P(SparseSolverTest, NonConvexQP)
//{
//    Mat<T> P(2, 2); P << 2, 5, 5, 1;
//    Vec<T> c(2); c << 3, 4;
//
//    SparseMat<T, I> A(0, 2);
//    Vec<T> b(0);
//
//    Mat<T> G(5, 2); G << -1, 0, 0, -1, -1, 3, 2, 5, 3, 4;
//    Vec<T> h(5); h << 0, 0, -15, 100, 80;
//
//    SparseSolver<T, I, TypeParam::Mode> solver;
//    solver.settings().verbose = true;
//    solver.setup(P.sparseView(), c, A, b, G.sparseView(), nullopt, h, nullopt, nullopt);
//
//    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
//    Status status = solver.solve();
//    PIQP_EIGEN_MALLOC_ALLOWED();
//
//    ASSERT_EQ(status, Status::PIQP_NON_CONVEX);
//}

TEST_P(SparseSolverTest, StronglyConvexWithEqualityAndInequalities)
{
    isize dim = 20;
    isize n_eq = 10;
    isize n_ineq = 12;
    T sparsity_factor = 0.2;

    sparse::Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor);

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.settings().verbose = true;
    solver.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status = solver.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_SOLVED);
}

TEST_P(SparseSolverTest, NonStronglyConvexWithEqualityAndInequalities)
{
    isize dim = 20;
    isize n_eq = 10;
    isize n_ineq = 12;
    T sparsity_factor = 0.2;

    sparse::Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor, 0.5, 0.0);

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.settings().verbose = true;
    solver.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status = solver.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_SOLVED);
}

TEST_P(SparseSolverTest, SameResultWithRuizPreconditioner)
{
    isize dim = 20;
    isize n_eq = 10;
    isize n_ineq = 12;
    T sparsity_factor = 0.2;

    sparse::Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor, 0.5, 0.0);

    SparseSolver<T, I, sparse::IdentityPreconditioner<T, I>> solver_no_precon;
    solver_no_precon.settings().kkt_solver = GetParam();
    solver_no_precon.settings().eps_rel = 0;
    solver_no_precon.settings().verbose = true;
    solver_no_precon.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);

    SparseSolver<T, I, sparse::RuizEquilibration<T, I>> solver_ruiz;
    solver_ruiz.settings().kkt_solver = GetParam();
    solver_ruiz.settings().eps_rel = 0;
    solver_ruiz.settings().verbose = true;
    solver_ruiz.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status = solver_no_precon.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_SOLVED);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    status = solver_ruiz.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_SOLVED);

    ASSERT_LT((solver_no_precon.result().x - solver_ruiz.result().x).norm(), 1e-6);
//    ASSERT_LT((solver_no_precon.result().y - solver_ruiz.result().y).norm(), 1e-6);
//    ASSERT_LT((solver_no_precon.result().z - solver_ruiz.result().z).norm(), 1e-6);
//    ASSERT_LT((solver_no_precon.result().z_lb - solver_ruiz.result().z_lb).norm(), 1e-6);
//    ASSERT_LT((solver_no_precon.result().z_ub - solver_ruiz.result().z_ub).norm(), 1e-6);
//    ASSERT_LT((solver_no_precon.result().s - solver_ruiz.result().s).norm(), 1e-6);
//    // convert inf to something finite
//    ASSERT_LT((solver_no_precon.result().s_lb.cwiseMin(1e10) - solver_ruiz.result().s_lb.cwiseMin(1e10)).norm(), 1e-6);
//    ASSERT_LT((solver_no_precon.result().s_ub.cwiseMin(1e10) - solver_ruiz.result().s_ub.cwiseMin(1e10)).norm(), 1e-6);
//    ASSERT_LT((solver_no_precon.result().zeta - solver_ruiz.result().zeta).norm(), 1e-6);
//    ASSERT_LT((solver_no_precon.result().lambda - solver_ruiz.result().lambda).norm(), 1e-6);
//    ASSERT_LT((solver_no_precon.result().nu - solver_ruiz.result().nu).norm(), 1e-6);
//    ASSERT_LT((solver_no_precon.result().nu_lb - solver_ruiz.result().nu_lb).norm(), 1e-6);
//    ASSERT_LT((solver_no_precon.result().nu_ub - solver_ruiz.result().nu_ub).norm(), 1e-6);
}

TEST_P(SparseSolverTest, StronglyConvexOnlyEqualities)
{
    isize dim = 20;
    isize n_eq = 10;
    isize n_ineq = 0;
    T sparsity_factor = 0.2;

    sparse::Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor, 0.0);

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.settings().verbose = true;
    solver.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status = solver.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_SOLVED);
}

TEST_P(SparseSolverTest, StronglyConvexOnlyInequalities)
{
    isize dim = 20;
    isize n_eq = 0;
    isize n_ineq = 12;
    T sparsity_factor = 0.2;

    sparse::Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor);

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.settings().verbose = true;
    solver.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status = solver.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_SOLVED);
}

TEST_P(SparseSolverTest, StronglyConvexNoConstraints)
{
    isize dim = 20;
    isize n_eq = 0;
    isize n_ineq = 0;
    T sparsity_factor = 0.2;

    sparse::Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor, 0.0);

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.settings().verbose = true;
    solver.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status = solver.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_SOLVED);
}

TEST_P(SparseSolverTest, InfinityBounds)
{
    SparseMat<T, I> P(4, 4);
    P.insert(0, 0) = 1;
    P.insert(1, 1) = 1;
    P.insert(2, 2) = 1;
    P.insert(3, 3) = 1;
    P.makeCompressed();
    Vec<T> c(4); c << 1, 1, 1, 1;

    SparseMat<T, I> G(6, 4);
    G.insert(0, 0) = 1;
    G.insert(1, 0) = 1;
    G.insert(1, 2) = -1;
    G.insert(2, 0) = -1;
    G.insert(2, 2) = -1;
    G.insert(3, 0) = -1;
    G.insert(4, 0) = -1;
    G.insert(4, 2) = 1;
    G.insert(5, 0) = 1;
    G.insert(5, 2) = 1;
    G.makeCompressed();
    T inf = std::numeric_limits<T>::infinity();
    Vec<T> h(6); h << 1, 1, 1, 1, inf, inf;

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.settings().verbose = true;
    solver.setup(P, c, piqp::nullopt, piqp::nullopt, G, piqp::nullopt, h);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status = solver.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status, Status::PIQP_SOLVED);
    ASSERT_NEAR(solver.result().x(0), -0.5, 1e-6);
    ASSERT_NEAR(solver.result().x(1), -1.0, 1e-6);
    ASSERT_NEAR(solver.result().x(2), -0.5, 1e-6);
    ASSERT_NEAR(solver.result().x(3), -1.0, 1e-6);
}

// rows with both bounds infinite stay disabled when only G or only one of the bounds is updated
TEST_P(SparseSolverTest, InfinityBoundsUpdate)
{
    SparseMat<T, I> P(4, 4);
    P.setIdentity();
    P.makeCompressed();
    Vec<T> c(4); c << 1, 1, 1, 1;

    Mat<T> G_dense(6, 4); G_dense << 1,  0, 0,  0,
                                     1,  0, -1, 0,
                                     -1, 0, -1, 0,
                                     -1, 0, 0,  0,
                                     -1, 0, 1,  0,
                                     1,  0, 1,  0;
    SparseMat<T, I> G = G_dense.sparseView();
    T inf = std::numeric_limits<T>::infinity();
    Vec<T> h_l = Vec<T>::Constant(6, -inf);
    Vec<T> h_u(6); h_u << 1, 1, 1, 1, inf, inf;

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.settings().verbose = false;
    solver.setup(P, c, piqp::nullopt, piqp::nullopt, G, piqp::nullopt, h_u);

    auto expect_solution = [&solver]() {
        ASSERT_EQ(solver.solve(), Status::PIQP_SOLVED);
        EXPECT_NEAR(solver.result().x(0), -0.5, 1e-6);
        EXPECT_NEAR(solver.result().x(1), -1.0, 1e-6);
        EXPECT_NEAR(solver.result().x(2), -0.5, 1e-6);
        EXPECT_NEAR(solver.result().x(3), -1.0, 1e-6);
    };

    // the replacement bounds -1 <= G_i x <= 1 of the disabled rows would be violated by the solution
    G_dense.bottomRows(2) *= T(10);
    G = G_dense.sparseView();
    solver.update(piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, G);
    expect_solution();

    // updating only one bound keeps the other bound of the disabled rows infinite
    solver.update(piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, h_l);
    expect_solution();

    // enabling a disabled row again without passing G is rejected and leaves the problem unchanged,
    // otherwise the zeroed row would give the infeasible constraint 0 <= -0.5
    h_u(4) = T(-0.5);
    solver.update(piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, h_u);
    expect_solution();

    // with G the row is enabled again: -10 x_0 + 10 x_2 <= 0.5 is inactive, x_0 + x_2 is unbounded
    h_u(4) = T(0.5);
    solver.update(piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, G, piqp::nullopt, h_u);
    expect_solution();
    EXPECT_NEAR(solver.result().s_u(4), 0.5, 1e-6);
}

// bounds which are not updated keep their infinite entries through the unscaling and rescaling in update()
TEST_P(SparseSolverTest, InfinityBoundsPartialUpdate)
{
    rand::seed(1);
    sparse::Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(30, 10, 60, 0.2);

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);
    ASSERT_EQ(solver.solve(), Status::PIQP_SOLVED);

    auto expect_same_as_setup = [&]() {
        ASSERT_EQ(solver.solve(), Status::PIQP_SOLVED);
        SparseSolver<T, I> solver_setup;
        solver_setup.settings().kkt_solver = GetParam();
        solver_setup.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);
        ASSERT_EQ(solver_setup.solve(), Status::PIQP_SOLVED);
        EXPECT_LT((solver.result().x - solver_setup.result().x).norm(), 1e-6);
    };

    qp_model.h_u.array() += T(0.1);
    solver.update(piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, qp_model.h_u);
    expect_same_as_setup();

    qp_model.h_l.array() -= T(0.1);
    solver.update(piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, qp_model.h_l);
    expect_same_as_setup();
}

// an update with a matrix of another sparsity pattern, or with an input of wrong dimension, is refused and leaves
// the problem unchanged, also the data of the matrices passed with it
TEST_P(SparseSolverTest, RefusedUpdateKeepsProblem)
{
    Mat<T> P_dense(2, 2); P_dense << 6, 1,
                                     1, 4;
    SparseMat<T, I> P = P_dense.sparseView();
    Vec<T> c(2); c << -1, -4;
    Mat<T> G_dense(2, 2); G_dense << 1, 1,
                                     0, 1;
    SparseMat<T, I> G = G_dense.sparseView();
    Vec<T> h_u(2); h_u << 0.5, 1;

    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.setup(P, c, piqp::nullopt, piqp::nullopt, G, piqp::nullopt, h_u);
    ASSERT_EQ(solver.solve(), Status::PIQP_SOLVED);
    Vec<T> x = solver.result().x;

    auto expect_unchanged = [&]() {
        ASSERT_EQ(solver.solve(), Status::PIQP_SOLVED);
        EXPECT_LT((solver.result().x - x).norm(), 1e-6);
    };

    // P with fewer entries in the upper triangle of a column
    Mat<T> P_diag_dense(2, 2); P_diag_dense << 6, 0,
                                               0, 4;
    SparseMat<T, I> P_diag = P_diag_dense.sparseView();
    solver.update(P_diag);
    expect_unchanged();

    // G with as many entries, in rows of 1 and 2 entries instead of 2 and 1
    Mat<T> G_rows_dense(2, 2); G_rows_dense << 1, 0,
                                               1, 1;
    SparseMat<T, I> G_rows = G_rows_dense.sparseView();
    solver.update(piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, G_rows);
    expect_unchanged();

    // G with as many entries in each row, in other columns
    Mat<T> G_cols_dense(2, 2); G_cols_dense << 1,   1,
                                               -20, 0;
    SparseMat<T, I> G_cols = G_cols_dense.sparseView();
    solver.update(piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, G_cols);
    expect_unchanged();

    // a valid P passed with a c of wrong dimension
    SparseMat<T, I> P_scaled = (T(2) * P_dense).sparseView();
    Vec<T> c_wrong(3); c_wrong << 1, 1, 1;
    solver.update(P_scaled, c_wrong);
    expect_unchanged();

    // a valid update afterwards gives the solution of the new problem
    solver.update(P_scaled);
    ASSERT_EQ(solver.solve(), Status::PIQP_SOLVED);
    SparseSolver<T, I> solver_setup;
    solver_setup.settings().kkt_solver = GetParam();
    solver_setup.setup(P_scaled, c, piqp::nullopt, piqp::nullopt, G, piqp::nullopt, h_u);
    ASSERT_EQ(solver_setup.solve(), Status::PIQP_SOLVED);
    EXPECT_LT((solver.result().x - solver_setup.result().x).norm(), 1e-6);
}

// P is updated through its upper triangle: an update has to keep the pattern of the upper triangle of the setup,
// whether P is given as its upper triangle or in full
TEST_P(SparseSolverTest, UpdatePUpperTrianglePattern)
{
    Mat<T> P_dense(2, 2); P_dense << 6, 1,
                                     1, 4;
    Mat<T> P_upper_dense = P_dense.template triangularView<Eigen::Upper>();
    SparseMat<T, I> P_upper = P_upper_dense.sparseView();
    SparseMat<T, I> P_full_scaled = (T(2) * P_dense).sparseView();
    Vec<T> c(2); c << -1, -4;
    Mat<T> G_dense(2, 2); G_dense << 1, 1,
                                     0, 1;
    SparseMat<T, I> G = G_dense.sparseView();
    Vec<T> h_u(2); h_u << 0.5, 1;

    // the full P with the pattern of the upper triangle of the setup is accepted
    SparseSolver<T, I> solver;
    solver.settings().kkt_solver = GetParam();
    solver.setup(P_upper, c, piqp::nullopt, piqp::nullopt, G, piqp::nullopt, h_u);
    solver.update(P_full_scaled);
    ASSERT_EQ(solver.solve(), Status::PIQP_SOLVED);
    SparseSolver<T, I> solver_setup;
    solver_setup.settings().kkt_solver = GetParam();
    solver_setup.setup(P_full_scaled, c, piqp::nullopt, piqp::nullopt, G, piqp::nullopt, h_u);
    ASSERT_EQ(solver_setup.solve(), Status::PIQP_SOLVED);
    EXPECT_LT((solver.result().x - solver_setup.result().x).norm(), 1e-6);

    // a P with an entry more in the upper triangle than at setup is refused; its values were written into the
    // pattern of the setup before
    Mat<T> P_diag_dense(2, 2); P_diag_dense << 6, 0,
                                               0, 4;
    SparseMat<T, I> P_diag = P_diag_dense.sparseView();
    SparseSolver<T, I> solver_diag;
    solver_diag.settings().kkt_solver = GetParam();
    solver_diag.setup(P_diag, c, piqp::nullopt, piqp::nullopt, G, piqp::nullopt, h_u);
    ASSERT_EQ(solver_diag.solve(), Status::PIQP_SOLVED);
    Vec<T> x_diag = solver_diag.result().x;
    solver_diag.update(P_full_scaled);
    ASSERT_EQ(solver_diag.solve(), Status::PIQP_SOLVED);
    EXPECT_LT((solver_diag.result().x - x_diag).norm(), 1e-6);
}

TEST_P(SparseSolverTest, CopyConstructor)
{
    isize dim = 20;
    isize n_eq = 10;
    isize n_ineq = 12;
    T sparsity_factor = 0.2;

    sparse::Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor);

    SparseSolver<T, I> solver1;
    solver1.settings().verbose = true;
    solver1.settings().kkt_solver = GetParam();
    solver1.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);

    SparseSolver<T, I> solver2(solver1);

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status1 = solver1.solve();
    Status status2 = solver2.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status1, Status::PIQP_SOLVED);
    ASSERT_EQ(status2, Status::PIQP_SOLVED);
    expect_results_identical(solver1.result(), solver2.result());
}

TEST_P(SparseSolverTest, MoveConstructor)
{
    isize dim = 20;
    isize n_eq = 10;
    isize n_ineq = 12;
    T sparsity_factor = 0.2;

    sparse::Model<T, I> qp_model = rand::sparse_strongly_convex_qp<T, I>(dim, n_eq, n_ineq, sparsity_factor);

    SparseSolver<T, I> solver1;
    solver1.settings().verbose = true;
    solver1.settings().kkt_solver = GetParam();
    solver1.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);

    SparseSolver<T, I> reference;
    reference.settings() = solver1.settings();
    reference.setup(qp_model.P, qp_model.c, qp_model.A, qp_model.b, qp_model.G, qp_model.h_l, qp_model.h_u, qp_model.x_l, qp_model.x_u);

    SparseSolver<T, I> solver2(std::move(solver1));

    PIQP_EIGEN_MALLOC_NOT_ALLOWED();
    Status status2 = solver2.solve();
    PIQP_EIGEN_MALLOC_ALLOWED();

    ASSERT_EQ(status2, Status::PIQP_SOLVED);
    ASSERT_EQ(reference.solve(), Status::PIQP_SOLVED);
    expect_results_identical(solver2.result(), reference.result());
}

INSTANTIATE_TEST_SUITE_P(
    KKTSolver,
    SparseSolverTest,
    ::testing::Values(KKTSolver::sparse_ldlt,
                      KKTSolver::sparse_ldlt_eq_cond,
                      KKTSolver::sparse_ldlt_ineq_cond,
                      KKTSolver::sparse_ldlt_cond,
                      KKTSolver::sparse_multistage)
);
