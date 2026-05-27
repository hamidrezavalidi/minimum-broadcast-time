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
callbacks    Gurobi callbacks for dynamic facet separation.
solver       Master solve pipeline (binary search over r).
"""

__version__ = "0.1.0"
