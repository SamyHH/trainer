# setup.py
from setuptools import setup
from setuptools import find_packages

with open("requirements.txt") as f:
    content = f.readlines()
requirements = [x.strip() for x in content if "git+" not in x]


setup(name='trainer',
      description="package of tools for trainer le wagon project",
      install_requires=requirements,
      packages=find_packages()) # You can have several packages, try it
