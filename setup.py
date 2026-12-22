from setuptools import setup, find_packages

setup(
    name="minimum-broadcast-time",
    version="1.0.0",
    description="A bottom-up exact solver and strong bounds for the "
                "minimum broadcast time problem.",
    license="MIT",
    packages=find_packages(),
    install_requires=[
        "gurobipy>=11.0",
        "numpy>=1.20",
        "ortools>=9.10",
    ],
    python_requires=">=3.8",
)
