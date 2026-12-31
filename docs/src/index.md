# RobustAndersonAcceleration

```@docs
RobustAndersonAcceleration.RobustAndersonAcceleration
```

## A worked example

```@repl
import RobustAndersonAcceleration as RAA
f(x) = @. abs(x - 1)^0.5 + 1
r = RAA.fixed_point(f, [0.1, 0.2, 0.3])
r.converged                     # converged
r.x                             # this is the solution
f(r.x)                          # ≈ r.x
r.residual                      # f(r.x) .- r.x
r.diagnostics                   # ill-conditioning, but solver worked
```

## The solver and the result

```@docs
RobustAndersonAcceleration.fixed_point
RobustAndersonAcceleration.FixedPointResult
```

## Customizing the solver and convergence

These are the only methods implemented by the package, it is straightforward to use other solvers and convergence criteria by providing callables that support the same methods.

```@docs
RobustAndersonAcceleration.SVDSolver
RobustAndersonAcceleration.RelAbsDiff
```
