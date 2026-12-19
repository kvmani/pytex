"""Map the canonical schema directory into the wheel alongside source packages."""

from setuptools import find_namespace_packages, setup

setup(packages=[*find_namespace_packages(where="src"), "pytex._schemas"])
