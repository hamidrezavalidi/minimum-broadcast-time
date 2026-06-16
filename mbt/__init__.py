"""
mbt-haugland: Strengthening Haugland 2024's stable-set formulation
for the minimum broadcast time problem.

Modules
-------
graphs       Graph builders, BFS, adjacency utilities.
bounds       Polynomial-time lower bounds (eccentricity, log, IHTV).
haugland     Haugland 2024 stable-set IP construction.
facets       Facet-defining clique inequalities (13a), (13b).
disjunctive  Disjunctive cut on the source's first call.
callbacks    Gurobi callbacks for dynamic facet (and precedence) separation.
precedence   Lifted first-call precedence inequalities (enumerate/separate/static).
symmetry     Static neighbor-ordering symmetry-breaking (twin / AHU detection).
warmstart    Greedy normal-form schedule -> Gurobi MIP start.
solver       Master solve pipeline (binary search over r).
strengthened Strengthened pipeline: warm start + symmetry + precedence + clique
             cuts, with sound time-limit bound reporting.
desousa      de Sousa et al. (2018) time-indexed optimisation model (baseline).
iht          Ivanova-Haugland-Tvedt (2023) decision model (2) (baseline).
"""

__version__ = "0.1.0"
