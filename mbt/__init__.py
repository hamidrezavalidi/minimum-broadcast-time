"""
Exact solution of the minimum broadcast time problem (telephone model).

Algorithm
---------
bottomup       bottom-up solver: bounds, LP phase, two-engine oracle
deadlines      deadlines from cut vertices and the cut-vertex lower bound
ub             adaptive forest heuristic and local search on broadcast trees
bounds         eccentricity, logarithmic, degree, and distance bounds
cliquesep      array-based separation of the clique inequalities
symmetry       ordering inequalities for twin neighbors of the source
graphs         graph families, input and output, breadth-first search

Methods from the literature
---------------------------
desousa        time-indexed model of de Sousa et al. (2018)
iht            decision model of Ivanova, Haugland, and Tvedt (2025)
strengthened   method of Haugland (2024); uses haugland, facets, callbacks
tba            tree-based algorithm of Harutyunyan and Shao (2006)
heuristics_lit breadth-first tree, matching, and block heuristics; schedule checker

Further modules
---------------
jdd            bound from degrees and distances
precedence     first-call precedence inequalities (tested, not used)
"""

__version__ = "1.0.0"
