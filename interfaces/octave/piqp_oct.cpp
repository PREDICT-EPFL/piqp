// This file is part of PIQP.
//
// Copyright (c) 2024 EPFL
// Copyright (c) 2017 Bartolomeo Stellato
//
// This source code is licensed under the BSD 2-Clause License found in the
// LICENSE file in the root directory of this source tree.

#include <octave/oct.h>
#include "piqp/piqp.hpp"

#define STRINGIFY(x) #x
#define MACRO_STRINGIFY(x) STRINGIFY(x)

#define PIQP_MEX_SIGNATURE 0x271C1A7A

#ifndef PIQP_VERSION
#define PIQP_VERSION 0.8.0
#endif

using Vec = Eigen::Matrix<double, Eigen::Dynamic, 1>;
using IVec = Eigen::Matrix<int, Eigen::Dynamic, 1>;
using Mat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
using SparseMat = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

using DenseSolver = piqp::DenseSolver<double>;
using SparseSolver = piqp::SparseSolver<double, int>;

class piqp_oct_handle
{
public:
    explicit piqp_oct_handle(DenseSolver* ptr) : m_signature(PIQP_MEX_SIGNATURE), m_is_dense(true), m_ptr(ptr) {}
    explicit piqp_oct_handle(SparseSolver* ptr) : m_signature(PIQP_MEX_SIGNATURE), m_is_dense(false), m_ptr(ptr) {}
    bool isValid() const { return m_signature == PIQP_MEX_SIGNATURE; }
    bool isDense() const { return m_is_dense; }
    DenseSolver* as_dense_ptr() { return static_cast<DenseSolver*>(m_ptr); }
    SparseSolver* as_sparse_ptr() { return static_cast<SparseSolver*>(m_ptr); }

private:
    uint32_t m_signature;
    bool m_is_dense;
    void* m_ptr;
};

template<typename T>
inline octave_value create_oct_handle(T* ptr)
{
    return octave_value(octave_uint64(reinterpret_cast<uint64_t>(new piqp_oct_handle(ptr))));
}

inline piqp_oct_handle* get_oct_handle(const octave_value& in)
{
    if (!in.is_scalar_type() || !in.is_uint64_type()) {
        error("Input must be a real uint64 scalar.");
    }
    auto *ptr = reinterpret_cast<piqp_oct_handle*>(in.uint64_scalar_value().value());
    if (!ptr->isValid()) {
        error("Handle not valid.");
    }
    return ptr;
}

inline void destroy_oct_handle(const octave_value& in)
{
    delete get_oct_handle(in);
}

inline IVec to_int_vec(octave_idx_type* data, int n)
{
    return Eigen::Map<Eigen::Matrix<octave_idx_type, Eigen::Dynamic, 1>>(data, n).cast<int>();
}

inline octave_value eigen_to_ov(const Vec& vec)
{
    NDArray arr(dim_vector(vec.rows(), 1));
    Eigen::Map<Vec>(arr.fortran_vec(), vec.rows()) = vec;
    return octave_value(arr);
}

inline octave_value eigen_to_ov(const Mat& mat)
{
    Matrix arr(mat.rows(), mat.cols());
    Eigen::Map<Mat>(arr.fortran_vec(), mat.rows(), mat.cols()) = mat;
    return octave_value(arr);
}

inline octave_value eigen_to_ov(const SparseMat& mat)
{
    // explicit casts, otherwise the constructor call is ambiguous if Eigen::Index is not octave_idx_type (e.g. on macOS)
    SparseMatrix arr(static_cast<octave_idx_type>(mat.rows()), static_cast<octave_idx_type>(mat.cols()),
                     static_cast<octave_idx_type>(mat.nonZeros()));
    for (Eigen::Index j = 0; j <= mat.cols(); j++) {
        arr.xcidx(j) = mat.outerIndexPtr()[j];
    }
    for (Eigen::Index k = 0; k < mat.nonZeros(); k++) {
        arr.xridx(k) = mat.innerIndexPtr()[k];
        arr.xdata(k) = mat.valuePtr()[k];
    }
    return octave_value(arr);
}

piqp::KKTSolver kkt_solver_from_string(const std::string& kkt_solver, bool is_dense)
{
    if (kkt_solver == "dense_cholesky") return piqp::KKTSolver::dense_cholesky;
    if (kkt_solver == "sparse_ldlt") return piqp::KKTSolver::sparse_ldlt;
    if (kkt_solver == "sparse_ldlt_eq_cond") return piqp::KKTSolver::sparse_ldlt_eq_cond;
    if (kkt_solver == "sparse_ldlt_ineq_cond") return piqp::KKTSolver::sparse_ldlt_ineq_cond;
    if (kkt_solver == "sparse_ldlt_cond") return piqp::KKTSolver::sparse_ldlt_cond;
    if (kkt_solver == "sparse_multistage") return piqp::KKTSolver::sparse_multistage;
    if (kkt_solver == "sparse_multistage_parallel") return piqp::KKTSolver::sparse_multistage_parallel;
    if (is_dense) {
        warning("Unknown kkt_solver, using dense_cholesky as a fallback.");
        return piqp::KKTSolver::dense_cholesky;
    }
    warning("Unknown kkt_solver, using sparse_ldlt as a fallback.");
    return piqp::KKTSolver::sparse_ldlt;
}

octave_value settings_to_ov_struct(const piqp::Settings<double>& settings)
{
    octave_scalar_map ov_struct;

    ov_struct.assign("rho_init", octave_value(settings.rho_init));
    ov_struct.assign("delta_init", octave_value(settings.delta_init));
    ov_struct.assign("eps_abs", octave_value(settings.eps_abs));
    ov_struct.assign("eps_rel", octave_value(settings.eps_rel));
    ov_struct.assign("check_duality_gap", octave_value(settings.check_duality_gap));
    ov_struct.assign("eps_duality_gap_abs", octave_value(settings.eps_duality_gap_abs));
    ov_struct.assign("eps_duality_gap_rel", octave_value(settings.eps_duality_gap_rel));
    ov_struct.assign("infeasibility_threshold", octave_value(settings.infeasibility_threshold));
    ov_struct.assign("eps_primal_inf", octave_value(settings.eps_primal_inf));
    ov_struct.assign("eps_dual_inf", octave_value(settings.eps_dual_inf));
    ov_struct.assign("reg_lower_limit", octave_value(settings.reg_lower_limit));
    ov_struct.assign("reg_finetune_lower_limit", octave_value(settings.reg_finetune_lower_limit));
    ov_struct.assign("reg_finetune_primal_update_threshold", octave_value(settings.reg_finetune_primal_update_threshold));
    ov_struct.assign("reg_finetune_dual_update_threshold", octave_value(settings.reg_finetune_dual_update_threshold));
    ov_struct.assign("max_iter", octave_value(settings.max_iter));
    ov_struct.assign("max_factor_retires", octave_value(settings.max_factor_retires));
    ov_struct.assign("preconditioner_scale_cost", octave_value(settings.preconditioner_scale_cost));
    ov_struct.assign("preconditioner_reuse_on_update", octave_value(settings.preconditioner_reuse_on_update));
    ov_struct.assign("preconditioner_iter", octave_value(settings.preconditioner_iter));
    ov_struct.assign("tau", octave_value(settings.tau));
    ov_struct.assign("kkt_solver", octave_value(piqp::kkt_solver_to_string(settings.kkt_solver)));
    ov_struct.assign("num_threads", octave_value(settings.num_threads));
    ov_struct.assign("iterative_refinement_always_enabled", octave_value(settings.iterative_refinement_always_enabled));
    ov_struct.assign("iterative_refinement_eps_abs", octave_value(settings.iterative_refinement_eps_abs));
    ov_struct.assign("iterative_refinement_eps_rel", octave_value(settings.iterative_refinement_eps_rel));
    ov_struct.assign("iterative_refinement_max_iter", octave_value(settings.iterative_refinement_max_iter));
    ov_struct.assign("iterative_refinement_min_improvement_rate", octave_value(settings.iterative_refinement_min_improvement_rate));
    ov_struct.assign("iterative_refinement_static_regularization_eps", octave_value(settings.iterative_refinement_static_regularization_eps));
    ov_struct.assign("iterative_refinement_static_regularization_rel", octave_value(settings.iterative_refinement_static_regularization_rel));
    ov_struct.assign("enable_derivatives", octave_value(settings.enable_derivatives));
    ov_struct.assign("derivative_smoothing", octave_value(settings.derivative_smoothing));
    ov_struct.assign("derivative_smoothing_mu", octave_value(settings.derivative_smoothing_mu));
    ov_struct.assign("derivative_smoothing_max_iter", octave_value(settings.derivative_smoothing_max_iter));
    ov_struct.assign("verbose", octave_value(settings.verbose));
    ov_struct.assign("compute_timings", octave_value(settings.compute_timings));

    return octave_value(ov_struct);
}

void copy_ov_struct_to_settings(const octave_scalar_map& ov_struct, piqp::Settings<double>& settings, bool is_dense)
{
    settings.rho_init = ov_struct.getfield("rho_init").double_value();
    settings.delta_init = ov_struct.getfield("delta_init").double_value();
    settings.eps_abs = ov_struct.getfield("eps_abs").double_value();
    settings.eps_rel = ov_struct.getfield("eps_rel").double_value();
    settings.check_duality_gap = ov_struct.getfield("check_duality_gap").bool_value();
    settings.eps_duality_gap_abs = ov_struct.getfield("eps_duality_gap_abs").double_value();
    settings.eps_duality_gap_rel = ov_struct.getfield("eps_duality_gap_rel").double_value();
    settings.infeasibility_threshold = ov_struct.getfield("infeasibility_threshold").double_value();
    settings.eps_primal_inf = ov_struct.getfield("eps_primal_inf").double_value();
    settings.eps_dual_inf = ov_struct.getfield("eps_dual_inf").double_value();
    settings.reg_lower_limit = ov_struct.getfield("reg_lower_limit").double_value();
    settings.reg_finetune_lower_limit = ov_struct.getfield("reg_finetune_lower_limit").double_value();
    settings.reg_finetune_primal_update_threshold = ov_struct.getfield("check_duality_gap").int_value();
    settings.reg_finetune_dual_update_threshold = ov_struct.getfield("reg_finetune_dual_update_threshold").int_value();
    settings.max_iter = ov_struct.getfield("max_iter").int_value();
    settings.max_factor_retires = ov_struct.getfield("max_factor_retires").int_value();
    settings.preconditioner_scale_cost = ov_struct.getfield("preconditioner_scale_cost").bool_value();
    settings.preconditioner_reuse_on_update = ov_struct.getfield("preconditioner_reuse_on_update").bool_value();
    settings.preconditioner_iter = ov_struct.getfield("preconditioner_iter").int_value();
    settings.tau = ov_struct.getfield("tau").double_value();
    settings.kkt_solver = kkt_solver_from_string(ov_struct.getfield("kkt_solver").string_value(), is_dense);
    settings.num_threads = ov_struct.getfield("num_threads").int_value();
    settings.iterative_refinement_always_enabled = ov_struct.getfield("iterative_refinement_always_enabled").bool_value();
    settings.iterative_refinement_eps_abs = ov_struct.getfield("iterative_refinement_eps_abs").double_value();
    settings.iterative_refinement_eps_rel = ov_struct.getfield("iterative_refinement_eps_rel").double_value();
    settings.iterative_refinement_max_iter = ov_struct.getfield("iterative_refinement_max_iter").int_value();
    settings.iterative_refinement_min_improvement_rate = ov_struct.getfield("iterative_refinement_min_improvement_rate").double_value();
    settings.iterative_refinement_static_regularization_eps = ov_struct.getfield("iterative_refinement_static_regularization_eps").double_value();
    settings.iterative_refinement_static_regularization_rel = ov_struct.getfield("iterative_refinement_static_regularization_rel").double_value();
    settings.enable_derivatives = ov_struct.getfield("enable_derivatives").bool_value();
    settings.derivative_smoothing = ov_struct.getfield("derivative_smoothing").bool_value();
    settings.derivative_smoothing_mu = ov_struct.getfield("derivative_smoothing_mu").double_value();
    settings.derivative_smoothing_max_iter = ov_struct.getfield("derivative_smoothing_max_iter").int_value();
    settings.verbose = ov_struct.getfield("verbose").bool_value();
    settings.compute_timings = ov_struct.getfield("compute_timings").bool_value();
}

// assigns the fields x, y, z_l, z_u, z_bl, z_bu, s_l, s_u, s_bl, s_bu
void assign_variables_fields(octave_scalar_map& ov_struct, const piqp::Variables<double>& vars)
{
    ov_struct.assign("x", eigen_to_ov(vars.x));
    ov_struct.assign("y", eigen_to_ov(vars.y));
    ov_struct.assign("z_l", eigen_to_ov(vars.z_l));
    ov_struct.assign("z_u", eigen_to_ov(vars.z_u));
    ov_struct.assign("z_bl", eigen_to_ov(vars.z_bl));
    ov_struct.assign("z_bu", eigen_to_ov(vars.z_bu));
    ov_struct.assign("s_l", eigen_to_ov(vars.s_l));
    ov_struct.assign("s_u", eigen_to_ov(vars.s_u));
    ov_struct.assign("s_bl", eigen_to_ov(vars.s_bl));
    ov_struct.assign("s_bu", eigen_to_ov(vars.s_bu));
}

octave_value result_to_ov_struct(const piqp::Result<double>& result)
{
    octave_scalar_map ov_info_struct;

    ov_info_struct.assign("status", octave_value(piqp::status_to_string(result.info.status)));
    ov_info_struct.assign("status_val", octave_value(result.info.status));
    ov_info_struct.assign("iter", octave_value(result.info.iter));
    ov_info_struct.assign("rho", octave_value(result.info.rho));
    ov_info_struct.assign("delta", octave_value(result.info.delta));
    ov_info_struct.assign("mu", octave_value(result.info.mu));
    ov_info_struct.assign("sigma", octave_value(result.info.sigma));
    ov_info_struct.assign("primal_step", octave_value(result.info.primal_step));
    ov_info_struct.assign("dual_step", octave_value(result.info.dual_step));
    ov_info_struct.assign("primal_res", octave_value(result.info.primal_res));
    ov_info_struct.assign("primal_res_rel", octave_value(result.info.primal_res_rel));
    ov_info_struct.assign("dual_res", octave_value(result.info.dual_res));
    ov_info_struct.assign("dual_res_rel", octave_value(result.info.dual_res_rel));
    ov_info_struct.assign("primal_res_reg", octave_value(result.info.primal_res_reg));
    ov_info_struct.assign("primal_res_reg_rel", octave_value(result.info.primal_res_reg_rel));
    ov_info_struct.assign("dual_res_reg", octave_value(result.info.dual_res_reg));
    ov_info_struct.assign("dual_res_reg_rel", octave_value(result.info.dual_res_reg_rel));
    ov_info_struct.assign("primal_prox_inf", octave_value(result.info.primal_prox_inf));
    ov_info_struct.assign("dual_prox_inf", octave_value(result.info.dual_prox_inf));
    ov_info_struct.assign("prev_primal_res", octave_value(result.info.prev_primal_res));
    ov_info_struct.assign("prev_dual_res", octave_value(result.info.prev_dual_res));
    ov_info_struct.assign("primal_obj", octave_value(result.info.primal_obj));
    ov_info_struct.assign("dual_obj", octave_value(result.info.dual_obj));
    ov_info_struct.assign("duality_gap", octave_value(result.info.duality_gap));
    ov_info_struct.assign("duality_gap_rel", octave_value(result.info.duality_gap_rel));
    ov_info_struct.assign("factor_retires", octave_value(result.info.factor_retires));
    ov_info_struct.assign("reg_limit", octave_value(result.info.reg_limit));
    ov_info_struct.assign("no_primal_update", octave_value(result.info.no_primal_update));
    ov_info_struct.assign("no_dual_update", octave_value(result.info.no_dual_update));
    ov_info_struct.assign("setup_time", octave_value(result.info.setup_time));
    ov_info_struct.assign("update_time", octave_value(result.info.update_time));
    ov_info_struct.assign("solve_time", octave_value(result.info.solve_time));
    ov_info_struct.assign("kkt_factor_time", octave_value(result.info.kkt_factor_time));
    ov_info_struct.assign("kkt_solve_time", octave_value(result.info.kkt_solve_time));
    ov_info_struct.assign("run_time", octave_value(result.info.run_time));

    octave_scalar_map ov_result_struct;

    assign_variables_fields(ov_result_struct, result);
    ov_result_struct.assign("info", octave_value(ov_info_struct));

    return octave_value(ov_result_struct);
}

octave_value get_struct_field(const octave_scalar_map& map, const std::string& name)
{
    if (!map.isfield(name)) {
        error("solve_result is missing the field '%s'.", name.c_str());
    }
    return map.getfield(name);
}

Vec ov_to_vec(const octave_value& value)
{
    NDArray arr = value.array_value();
    return Eigen::Map<const Vec>(arr.data(), arr.numel());
}

piqp::Result<double> ov_struct_to_result(const octave_scalar_map& map)
{
    piqp::Result<double> result;
    result.x = ov_to_vec(get_struct_field(map, "x"));
    result.y = ov_to_vec(get_struct_field(map, "y"));
    result.z_l = ov_to_vec(get_struct_field(map, "z_l"));
    result.z_u = ov_to_vec(get_struct_field(map, "z_u"));
    result.z_bl = ov_to_vec(get_struct_field(map, "z_bl"));
    result.z_bu = ov_to_vec(get_struct_field(map, "z_bu"));
    result.s_l = ov_to_vec(get_struct_field(map, "s_l"));
    result.s_u = ov_to_vec(get_struct_field(map, "s_u"));
    result.s_bl = ov_to_vec(get_struct_field(map, "s_bl"));
    result.s_bu = ov_to_vec(get_struct_field(map, "s_bu"));
    // only the status and the regularization are used by vjp() and jvp()
    octave_scalar_map info = get_struct_field(map, "info").scalar_map_value();
    result.info.status = (piqp::Status) get_struct_field(info, "status_val").int_value();
    result.info.rho = get_struct_field(info, "rho").double_value();
    result.info.delta = get_struct_field(info, "delta").double_value();
    return result;
}

template<typename Solver>
octave_value run_vjp(Solver& solver, const octave_value_list& args)
{
    // args(2), ..., args(11) are the gradients w.r.t. x, y, z_l, z_u, z_bl, z_bu, s_l, s_u, s_bl, s_bu,
    // args(12) is the solve result, empty arrays are treated as not provided
    Vec grad_values[10];
    piqp::optional<Eigen::Map<const Vec>> grads[10];
    for (int i = 0; i < 10; i++) {
        if (!args(2 + i).isempty()) {
            grad_values[i] = ov_to_vec(args(2 + i));
            grads[i].emplace(grad_values[i].data(), grad_values[i].rows());
        }
    }
    piqp::optional<piqp::Result<double>> solve_result;
    if (!args(12).isempty()) {
        solve_result = ov_struct_to_result(args(12).scalar_map_value());
    }

    piqp::Status status = solver.vjp(grads[0], grads[1], grads[2], grads[3], grads[4],
                                     grads[5], grads[6], grads[7], grads[8], grads[9],
                                     solve_result);

    octave_scalar_map ov_struct;
    ov_struct.assign("status", octave_value(piqp::status_to_string(status)));
    ov_struct.assign("status_val", octave_value((int) status));
    if (status == piqp::Status::PIQP_SOLVED) {
        const auto& g = solver.vjp_result();
        ov_struct.assign("P", eigen_to_ov(g.P));
        ov_struct.assign("c", eigen_to_ov(g.c));
        ov_struct.assign("A", eigen_to_ov(g.A));
        ov_struct.assign("b", eigen_to_ov(g.b));
        ov_struct.assign("G", eigen_to_ov(g.G));
        ov_struct.assign("h_l", eigen_to_ov(g.h_l));
        ov_struct.assign("h_u", eigen_to_ov(g.h_u));
        ov_struct.assign("x_l", eigen_to_ov(g.x_l));
        ov_struct.assign("x_u", eigen_to_ov(g.x_u));
    } else {
        for (const char* name : {"P", "c", "A", "b", "G", "h_l", "h_u", "x_l", "x_u"}) {
            ov_struct.assign(name, Matrix());
        }
    }
    return octave_value(ov_struct);
}

// copies of the perturbations of the matrices, in the matrix type of the solver
piqp::optional<Mat> ov_to_matrix(const DenseSolver&, const octave_value& value)
{
    piqp::optional<Mat> mat;
    if (!value.isempty()) {
        Matrix arr = value.matrix_value();
        mat = Eigen::Map<const Mat>(arr.data(), arr.rows(), arr.cols());
    }
    return mat;
}

piqp::optional<SparseMat> ov_to_matrix(const SparseSolver&, const octave_value& value)
{
    piqp::optional<SparseMat> mat;
    if (!value.isempty()) {
        SparseMatrix arr = value.sparse_matrix_value();
        int cols = (int) arr.cols();
        IVec cidx = to_int_vec(arr.xcidx(), cols + 1);
        IVec ridx = to_int_vec(arr.xridx(), cidx(cols));
        mat = SparseMat(Eigen::Map<const SparseMat>(arr.rows(), cols, cidx(cols), cidx.data(), ridx.data(), arr.xdata()));
    }
    return mat;
}

template<typename Solver>
octave_value run_jvp(Solver& solver, const octave_value_list& args)
{
    // args(2), ..., args(10) are the perturbations dP, dc, dA, db, dG, dh_l, dh_u, dx_l, dx_u,
    // args(11) is the solve result, empty arrays are treated as not provided
    auto dP = ov_to_matrix(solver, args(2));
    auto dA = ov_to_matrix(solver, args(4));
    auto dG = ov_to_matrix(solver, args(6));
    auto to_vec = [](const octave_value& value) {
        piqp::optional<Vec> vec;
        if (!value.isempty()) {
            vec = ov_to_vec(value);
        }
        return vec;
    };
    piqp::optional<Vec> dc = to_vec(args(3));
    piqp::optional<Vec> db = to_vec(args(5));
    piqp::optional<Vec> dh_l = to_vec(args(7));
    piqp::optional<Vec> dh_u = to_vec(args(8));
    piqp::optional<Vec> dx_l = to_vec(args(9));
    piqp::optional<Vec> dx_u = to_vec(args(10));
    piqp::optional<piqp::Result<double>> solve_result;
    if (!args(11).isempty()) {
        solve_result = ov_struct_to_result(args(11).scalar_map_value());
    }

    piqp::Status status = solver.jvp(dP, dc, dA, db, dG, dh_l, dh_u, dx_l, dx_u, solve_result);

    octave_scalar_map ov_struct;
    ov_struct.assign("status", octave_value(piqp::status_to_string(status)));
    ov_struct.assign("status_val", octave_value((int) status));
    if (status == piqp::Status::PIQP_SOLVED) {
        assign_variables_fields(ov_struct, solver.jvp_result());
    } else {
        for (const char* name : {"x", "y", "z_l", "z_u", "z_bl", "z_bu", "s_l", "s_u", "s_bl", "s_bu"}) {
            ov_struct.assign(name, Matrix());
        }
    }
    return octave_value(ov_struct);
}

DEFUN_DLD(piqp_oct, args, nargout, "-*- texinfo -*-\n@deftypefn {} {} piqp_oct (@dots{})\nInternal MEX interface of PIQP. Use the @code{piqp} class instead.\n@end deftypefn")
{
    if (args.length() < 1 || !args(0).is_string()) {
        error("First input should be a command string.");
    }

    if (args(0).string_value() == "new") {
        std::string backend;
        if (args.length() < 2) {
            backend = "sparse";
            warning("The sparse backend is automatically used. To get rid of this warning or use another backend, "
                    "provide the backend explicitly using piqp('dense') or piqp('sparse').");
        } else if (!args(1).is_string()) {
            error("Second input should be string less than 10 characters long.");
        } else {
            backend = args(1).string_value();
        }

        if (backend == "dense") {
            return create_oct_handle(new DenseSolver());
        } else if (backend == "sparse") {
            return create_oct_handle(new SparseSolver());
        } else {
            error("Second input must be 'dense' or 'sparse'.");
        }
        return {};
    }

    if (args(0).string_value() == "version") {
        return octave_value(MACRO_STRINGIFY(PIQP_VERSION));
    }

    // Check for a second input
    if (args.length() < 2) {
        error("Second input should be a class instance handle.");
    }
    piqp_oct_handle* oct_handle = get_oct_handle(args(1));

    // delete the object and its data
    if (args(0).string_value() == "delete") {
        if (oct_handle->isDense()) {
            if (oct_handle->as_dense_ptr()) {
                delete oct_handle->as_dense_ptr();
            }
        } else {
            if (oct_handle->as_sparse_ptr()) {
                delete oct_handle->as_sparse_ptr();
            }
        }

        //clean up the handle object
        destroy_oct_handle(args(1));
        // Warn if other commands were ignored
        if (nargout != 0 || args.length() != 2) {
            warning("Unexpected arguments ignored.");
        }
        return {};
    }

    // Get settings
    if (args(0).string_value() == "get_settings") {
        if (oct_handle->isDense()) {
            return settings_to_ov_struct(oct_handle->as_dense_ptr()->settings());
        } else {
            return settings_to_ov_struct(oct_handle->as_sparse_ptr()->settings());
        }
        return {};
    }

    // Update settings
    if (args(0).string_value() == "update_settings") {
        if (oct_handle->isDense()) {
            copy_ov_struct_to_settings(args(2).scalar_map_value(), oct_handle->as_dense_ptr()->settings(), oct_handle->isDense());
        } else {
            copy_ov_struct_to_settings(args(2).scalar_map_value(), oct_handle->as_sparse_ptr()->settings(), oct_handle->isDense());
        }
        return {};
    }

    // Get problem dimensions
    if (args(0).string_value() == "get_dimensions") {
        if (oct_handle->isDense()) {
            octave_value_list ret;
            ret.append(octave_value(oct_handle->as_dense_ptr()->result().x.rows()));
            ret.append(octave_value(oct_handle->as_dense_ptr()->result().y.rows()));
            ret.append(octave_value(oct_handle->as_dense_ptr()->result().z_l.rows()));
            return ret;
        } else {
            octave_value_list ret;
            ret.append(octave_value(oct_handle->as_sparse_ptr()->result().x.rows()));
            ret.append(octave_value(oct_handle->as_sparse_ptr()->result().y.rows()));
            ret.append(octave_value(oct_handle->as_sparse_ptr()->result().z_u.rows()));
            return ret;
        }
        return {};
    }

    if (args(0).string_value() == "setup") {
        const int n = args(2).int_value();
        const int p = args(3).int_value();
        const int m = args(4).int_value();

        const octave_value& P_ref = args(5);
        const octave_value& c_ref = args(6);
        const octave_value& A_ref = args(7);
        const octave_value& b_ref = args(8);
        const octave_value& G_ref = args(9);
        const octave_value& h_l_ref = args(10);
        const octave_value& h_u_ref = args(11);
        const octave_value& x_l_ref = args(12);
        const octave_value& x_u_ref = args(13);

        double c_value = c_ref.is_scalar_type() ? c_ref.double_value() : 0;
        double b_value = b_ref.is_scalar_type() ? b_ref.double_value() : 0;
        double h_l_value = h_l_ref.is_scalar_type() ? h_l_ref.double_value() : 0;
        double h_u_value = h_u_ref.is_scalar_type() ? h_u_ref.double_value() : 0;
        double x_l_value = x_l_ref.is_scalar_type() ? x_l_ref.double_value() : 0;
        double x_u_value = x_u_ref.is_scalar_type() ? x_u_ref.double_value() : 0;

        Eigen::Map<const Vec> c(c_ref.is_scalar_type() ? &c_value : c_ref.vector_value().data(), n);
        Eigen::Map<const Vec> b(b_ref.is_scalar_type() ? &b_value : b_ref.vector_value().data(), p);
        Eigen::Map<const Vec> h_l(h_l_ref.is_scalar_type() ? &h_l_value : h_l_ref.vector_value().data(), m);
        Eigen::Map<const Vec> h_u(h_u_ref.is_scalar_type() ? &h_u_value : h_u_ref.vector_value().data(), m);
        Eigen::Map<const Vec> x_l(x_l_ref.is_scalar_type() ? &x_l_value : x_l_ref.vector_value().data(), n);
        Eigen::Map<const Vec> x_u(x_u_ref.is_scalar_type() ? &x_u_value : x_u_ref.vector_value().data(), n);

        if (oct_handle->isDense()) {
            copy_ov_struct_to_settings(args(14).scalar_map_value(), oct_handle->as_dense_ptr()->settings(), oct_handle->isDense());

            double P_value = P_ref.is_scalar_type() ? P_ref.double_value() : 0;
            double A_value = A_ref.is_scalar_type() ? A_ref.double_value() : 0;
            double G_value = G_ref.is_scalar_type() ? G_ref.double_value() : 0;

            Eigen::Map<const Mat> P(P_ref.is_scalar_type() ? &P_value : P_ref.matrix_value().data(), n, n);
            Eigen::Map<const Mat> A(A_ref.is_scalar_type() ? &A_value : A_ref.matrix_value().data(), p, n);
            Eigen::Map<const Mat> G(G_ref.is_scalar_type() ? &G_value : G_ref.matrix_value().data(), m, n);

            oct_handle->as_dense_ptr()->setup(P, c, A, b, G, h_l, h_u, x_l, x_u);
        } else {
            copy_ov_struct_to_settings(args(14).scalar_map_value(), oct_handle->as_sparse_ptr()->settings(), oct_handle->isDense());

            IVec Pp = to_int_vec(P_ref.sparse_matrix_value().xcidx(), n + 1);
            IVec Pi = to_int_vec(P_ref.sparse_matrix_value().xridx(), Pp(n));
            Eigen::Map<SparseMat> P(n, n, (Eigen::Index) P_ref.nnz(), Pp.data(), Pi.data(), P_ref.sparse_matrix_value().xdata());

            IVec Ap = to_int_vec(A_ref.sparse_matrix_value().xcidx(), n + 1);
            IVec Ai = to_int_vec(A_ref.sparse_matrix_value().xridx(), Ap(n));
            Eigen::Map<SparseMat> A(p, n, (Eigen::Index) A_ref.nnz(), Ap.data(), Ai.data(), A_ref.sparse_matrix_value().xdata());

            IVec Gp = to_int_vec(G_ref.sparse_matrix_value().xcidx(), n + 1);
            IVec Gi = to_int_vec(G_ref.sparse_matrix_value().xridx(), Gp(n));
            Eigen::Map<SparseMat> G(m, n, (Eigen::Index) G_ref.nnz(), Gp.data(), Gi.data(), G_ref.sparse_matrix_value().xdata());

            oct_handle->as_sparse_ptr()->setup(P, c, A, b, G, h_l, h_u, x_l, x_u);
        }

        return {};
    }

    if (args(0).string_value() == "solve") {
        if (oct_handle->isDense()) {
            oct_handle->as_dense_ptr()->solve();
            return result_to_ov_struct(oct_handle->as_dense_ptr()->result());
        } else {
            oct_handle->as_sparse_ptr()->solve();
            return result_to_ov_struct(oct_handle->as_sparse_ptr()->result());
        }

        return {};
    }

    if (args(0).string_value() == "update") {
        const int n = args(2).int_value();
        const int p = args(3).int_value();
        const int m = args(4).int_value();

        const octave_value& P_ref = args(5);
        const octave_value& c_ref = args(6);
        const octave_value& A_ref = args(7);
        const octave_value& b_ref = args(8);
        const octave_value& G_ref = args(9);
        const octave_value& h_l_ref = args(10);
        const octave_value& h_u_ref = args(11);
        const octave_value& x_l_ref = args(12);
        const octave_value& x_u_ref = args(13);

        piqp::optional<Eigen::Map<const Vec>> c;
        piqp::optional<Eigen::Map<const Vec>> b;
        piqp::optional<Eigen::Map<const Vec>> h_l;
        piqp::optional<Eigen::Map<const Vec>> h_u;
        piqp::optional<Eigen::Map<const Vec>> x_l;
        piqp::optional<Eigen::Map<const Vec>> x_u;

        double c_value = c_ref.is_scalar_type() ? c_ref.double_value() : 0;
        double b_value = b_ref.is_scalar_type() ? b_ref.double_value() : 0;
        double h_l_value = h_l_ref.is_scalar_type() ? h_l_ref.double_value() : 0;
        double h_u_value = h_u_ref.is_scalar_type() ? h_u_ref.double_value() : 0;
        double x_l_value = x_l_ref.is_scalar_type() ? x_l_ref.double_value() : 0;
        double x_u_value = x_u_ref.is_scalar_type() ? x_u_ref.double_value() : 0;

        if (!c_ref.isempty()) { c.emplace(c_ref.is_scalar_type() ? &c_value : c_ref.vector_value().data(), n); }
        if (!b_ref.isempty()) { b.emplace(b_ref.is_scalar_type() ? &b_value : b_ref.vector_value().data(), p); }
        if (!h_l_ref.isempty()) { h_l.emplace(h_l_ref.is_scalar_type() ? &h_l_value : h_l_ref.vector_value().data(), m); }
        if (!h_u_ref.isempty()) { h_u.emplace(h_u_ref.is_scalar_type() ? &h_u_value : h_u_ref.vector_value().data(), m); }
        if (!x_l_ref.isempty()) { x_l.emplace(x_l_ref.is_scalar_type() ? &x_l_value : x_l_ref.vector_value().data(), n); }
        if (!x_u_ref.isempty()) { x_u.emplace(x_u_ref.is_scalar_type() ? &x_u_value : x_u_ref.vector_value().data(), n); }

        if (oct_handle->isDense()) {
            piqp::optional<Eigen::Map<const Mat>> P;
            piqp::optional<Eigen::Map<const Mat>> A;
            piqp::optional<Eigen::Map<const Mat>> G;

            double P_value = P_ref.is_scalar_type() ? P_ref.double_value() : 0;
            double A_value = A_ref.is_scalar_type() ? A_ref.double_value() : 0;
            double G_value = G_ref.is_scalar_type() ? G_ref.double_value() : 0;

            if (!P_ref.isempty()) { P.emplace(P_ref.is_scalar_type() ? &P_value : P_ref.matrix_value().data(), n, n); }
            if (!A_ref.isempty()) { A.emplace(A_ref.is_scalar_type() ? &A_value : A_ref.matrix_value().data(), p, n); }
            if (!G_ref.isempty()) { G.emplace(G_ref.is_scalar_type() ? &G_value : G_ref.matrix_value().data(), m, n); }

            oct_handle->as_dense_ptr()->update(P, c, A, b, G, h_l, h_u, x_l, x_u);
        } else {
            piqp::optional<Eigen::Map<SparseMat>> P;
            IVec Pp;
            IVec Pi;
            if (!P_ref.isempty()) {
                Pp = to_int_vec(P_ref.sparse_matrix_value().xcidx(), n + 1);
                Pi = to_int_vec(P_ref.sparse_matrix_value().xridx(), Pp(n));
                P = Eigen::Map<SparseMat>(n, n, (Eigen::Index) P_ref.nnz(), Pp.data(), Pi.data(), P_ref.sparse_matrix_value().xdata());
            }

            piqp::optional<Eigen::Map<SparseMat>> A;
            IVec Ap;
            IVec Ai;
            if (!A_ref.isempty()) {
                Ap = to_int_vec(A_ref.sparse_matrix_value().xcidx(), n + 1);
                Ai = to_int_vec(A_ref.sparse_matrix_value().xridx(), Ap(n));
                A = Eigen::Map<SparseMat>(p, n, (Eigen::Index) A_ref.nnz(), Ap.data(), Ai.data(), A_ref.sparse_matrix_value().xdata());
            }

            piqp::optional<Eigen::Map<SparseMat>> G;
            IVec Gp;
            IVec Gi;
            if (!G_ref.isempty()) {
                Gp = to_int_vec(G_ref.sparse_matrix_value().xcidx(), n + 1);
                Gi = to_int_vec(G_ref.sparse_matrix_value().xridx(), Gp(n));
                G = Eigen::Map<SparseMat>(m, n, (Eigen::Index) G_ref.nnz(), Gp.data(), Gi.data(), G_ref.sparse_matrix_value().xdata());
            }

            oct_handle->as_sparse_ptr()->update(P, c, A, b, G, h_l, h_u, x_l, x_u);
        }

        return {};
    }

    if (args(0).string_value() == "jvp") {
        if (args.length() != 12) {
            error("jvp expects 9 perturbations and a solve result.");
        }
        if (oct_handle->isDense()) {
            return run_jvp(*oct_handle->as_dense_ptr(), args);
        } else {
            return run_jvp(*oct_handle->as_sparse_ptr(), args);
        }
    }

    if (args(0).string_value() == "vjp") {
        if (args.length() != 13) {
            error("vjp expects 10 cotangents and a solve result.");
        }
        if (oct_handle->isDense()) {
            return run_vjp(*oct_handle->as_dense_ptr(), args);
        } else {
            return run_vjp(*oct_handle->as_sparse_ptr(), args);
        }
    }

    // Got here, so command not recognized
    error("Command not recognized.");
}
