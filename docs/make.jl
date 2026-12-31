# see documentation at https://juliadocs.github.io/Documenter.jl/stable/

using Documenter, RobustAndersonAcceleration

makedocs(
    modules = [RobustAndersonAcceleration],
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", nothing) == "true"),
    authors = "Tamás K. Papp",
    sitename = "RobustAndersonAcceleration.jl",
    pages = Any["index.md"],
    checkdocs = :exports,
)

# Some setup is needed for documentation deployment, see “Hosting Documentation” and
# deploydocs() in the Documenter manual for more information.
deploydocs(
    repo = "github.com/tpapp/RobustAndersonAcceleration.jl.git",
    push_preview = true
)
