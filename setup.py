from setuptools import setup, find_packages

setup(
    name="minimum-broadcast-time",
    version="0.2.0",
    description="A bottom-up exact solver and strong bounds for the "
                "minimum broadcast time problem.",
    license="MIT",
    packages=find_packages(),
    install_requires=[
        "gurobipy>=11.0",
        "numpy>=1.20",
        "networkx>=3.0",
    ],
    extras_require={"cpsat": ["ortools>=9.0"]},
    python_requires=">=3.8",
)
