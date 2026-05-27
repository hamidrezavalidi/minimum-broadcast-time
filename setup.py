from setuptools import setup, find_packages

setup(
    name="mbt-haugland",
    version="0.1.0",
    description="Strengthening Haugland 2024's stable-set IP for minimum "
                "broadcast time, with disjunctive cuts and structural theorems.",
    author="The mbt-haugland authors",
    license="MIT",
    packages=find_packages(),
    install_requires=[
        "gurobipy>=11.0",
        "numpy>=1.20",
        "networkx>=3.0",
    ],
    python_requires=">=3.8",
)
