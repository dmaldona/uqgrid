# Run ExaJuGO's own base case with an Ipopt observer. The final system files
# describe the optimizer's solution, while selected.txt is the input for PF.
using JuMP, Ipopt, Random
include(joinpath(dirname(Base.active_project()), "modules", "SCACOPFSubproblems.jl"))
using .SCACOPFSubproblems

# Both ExaJuGO versions construct Model(solver) inside solve_basecase. Supply
# our instrumented model without copying the objective or assuming column order.
struct ObservedSolver
    model::Model
end
JuMP.Model(solver::ObservedSolver) = solver.model

function require_convergence(model)
    optimize!(model; ignore_optimize_hook=true)
    status = termination_status(model)
    if !(status in (MOI.LOCALLY_SOLVED, MOI.OPTIMAL) && primal_status(model) == MOI.FEASIBLE_POINT)
        error("ACOPF did not converge: $status, $(primal_status(model))")
    end
end

function sample_acopf(seed, mode, raw, rop, solution_dir, system_dir)
    mode in ("final", "intermediate") || error("Invalid sampling mode: $mode")
    psd = SCACOPFdata(raw_filename=raw, rop_filename=rop)
    model = Model(optimizer_with_attributes(Ipopt.Optimizer, "sb" => "yes"))
    set_optimize_hook(model, require_convergence)
    rng = Xoshiro(parse(UInt32, seed))
    previous = Float64[]
    selected = Float64[]
    k = last = 0
    complete = true

    function observe(_, it, args...)
        # Ipopt maps restoration iterates back to the original variables.
        # Count a repeated iteration index only once and exclude step zero.
        it == last && return true
        complete &= it == last + 1
        # Iteration j becomes eligible only when j+1 exists. Reservoir
        # sampling then gives each of 1,...,N-1 probability 1/(N-1).
        if last > 0 && rand(rng, 1:last) == 1
            selected, k = previous, last
        end
        inner = unsafe_backend(model).inner
        previous = zeros(inner.n)
        Ipopt.GetIpoptCurrentIterate(inner, false, inner.n, previous, C_NULL, C_NULL,
                                     inner.m, C_NULL, C_NULL)
        last = it
        return true
    end
    if mode == "intermediate"
        MOI.set(model, Ipopt.CallbackFunction(), observe)
    end
    result = solve_basecase(psd, ObservedSolver(model); output_dir=system_dir)
    final = result isa Tuple ? first(result) : result
    n = MOI.get(model, MOI.BarrierIterations())
    if n < 1 || (mode == "intermediate" && n < 2)
        println(stderr, "ACOPF has no eligible $mode iteration (N=$n)")
        exit(3)
    end
    sample = final
    if mode == "intermediate"
        complete && last == n && 1 <= k < n || error("Incomplete Ipopt iteration sequence")
        all(isfinite, selected) || error("Nonfinite Ipopt iterate")
        values(key) = Float64[selected[Ipopt.column(optimizer_index(v))] for v in model[key]]
        sample = BasecaseSolution(psd, values(:v_n), values(:theta_n), values(:b_s),
                                  values(:p_g), values(:q_g), nothing, nothing)
    else
        k = n
    end
    mkpath(solution_dir)
    write_solution(solution_dir, psd, final)
    write_solution(solution_dir, psd, sample; filename="/selected.txt")
    write(joinpath(solution_dir, "iteration.txt"), "$k $n\n")
end

sample_acopf(ARGS...)
