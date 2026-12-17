#=
https://www.linkedin.com/pulse/perfect-fit-meinolf-sellmann-9qfwe/
=#

import CSV: read as read_csv
using DataFrames

data = read_csv("data/puzzles/insideopt_26w46.csv", DataFrame)


# Deterministic simple model
using JuMP
import HiGHS
import LinearAlgebra: dot

mdl = JuMP.Model(HiGHS.Optimizer)
N = size(data, 1)

@variable(mdl, y[1:N], Bin)
@constraint(mdl, capex, dot(y, data[!, "Capex"]) <= 4.0)
@constraint(mdl, engineer_months, dot(y, data[!, "Engineer-months"]) <= 60)
@constraint(mdl, downtime, dot(y, data[!, "Downtime"]) <= 5)
@constraint(mdl, E_only_with_A, y[5] <= y[1])
@objective(mdl, Max, dot(y, data[!, "Benefit"]))
optimize!(mdl)

selected_deterministic = Bool.(value.(y))
val = objective_value(mdl)
println("Selected:\n--------------------------")
for s in data[selected_deterministic, "Project"]
    println(s)
end
println("\nValue: USD $(val)M")

# Stochastic
n_MC::Int = 10_000
eng_factor = 0.9 .+ rand(Float64, (n_MC, N)) ./ 2
eng_months = reduce(hcat, [data[!, "Engineer-months"] .* c for c in eachrow(eng_factor)])'

has_downtime = findall(!=(0), data[!, "Downtime"])
add_downtime = Int.(rand(Float64, (n_MC, length(has_downtime))) .<= 0.3)
downtime = repeat(data[!, "Downtime"]', n_MC, 1)
for (k, j) in enumerate(has_downtime)
    downtime[:, j] += add_downtime[:, k]
end

import Statistics: mean
mean(downtime, dims=1)

function simulate(X, eng_months, downtime, benefits)
    m, n = size(eng_months)
    if size(downtime, 1) != m || size(downtime, 2) != n
        throw(DimensionMismatch("`eng_months` and `downtime` must have same number of rows and columns"))
    end
    if length(benefits) != n
        throw(DimensionMismatch("`benefits` must have the same number of rows as `eng_months` and `downtime`"))
    end

    acc_time = zeros(m)
    acc_downtime = zeros(Int, m)
    acc_benefits = zeros(m)

    for j in X
        j == 0 && break
        acc_time .+= eng_months[:, j] / 5.0
        acc_downtime .+= downtime[:, j]
        acc_benefits[acc_time .<= 12.0] .+= benefits[j]
    end

    downtime_penalty = [max(0, t - 5) * 0.4 for t in acc_downtime]
    return acc_benefits - downtime_penalty
end

x_static = [findall(!=(0), selected_deterministic); 0]
static_sol_outcome = simulate(x_static, eng_months, downtime, benefits)
val_stoch = mean(static_sol_outcome)
println("\n\nValue on uncertain params: USD $(val_stoch)M")

using Metaheuristics

function objective(x, capex, eng_months, downtime, benefits, aggregator = x -> -mean(x))
    pos_A, pos_E, pos_term = findfirst(==(1), x), findfirst(==(5), x), findfirst(==(0), x)
    if pos_E < pos_term && pos_A > pos_term
        # E included but A not
        return 10.0
    end

    agg_capex = sum(capex[x[begin:pos_term-1]], init=0.0)
    if agg_capex > 4.0
        return 10.0
    end

    outcomes = simulate(x, eng_months, downtime, benefits)
    return aggregator(outcomes)
end

space = PermutationSpace(0:N)

## A: Optimizing mean outcome
res = optimize(x -> objective(x, data[!, "Capex"], eng_months, downtime, benefits), space, GA)
x_robust_mean = collect(Iterators.takewhile(!=(0), minimizer(res)))
val_robust_mean = -minimum(res)
println("Selected for robust optmization of the mean:\n--------------------------")
for s in data[x_robust_mean, "Project"]
    println(s)
end
println("\nValue: USD $(val_robust_mean)M")

## B: Optimizing Pr(value >= 3)
aggregator(x) = - sum(x .>= 3.0) / length(x)
res_pr = optimize(x -> objective(x, data[!, "Capex"], eng_months, downtime, benefits, aggregator), space, GA)
x_robust_pr = collect(Iterators.takewhile(!=(0), minimizer(res_pr)))
val_robust_pr = -minimum(res_pr)
println("Selected for robust optmization Pr(x >= 3.0M):\n--------------------------")
for s in data[x_robust_pr, "Project"]
    println(s)
end
println("\nProbability = $(val_robust_pr)")
