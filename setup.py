# Modified from the Motional nuPlan devkit by the Neuro-Symbolic Drive contributors.
import os

import setuptools

# Change directory to allow installation from anywhere
script_folder = os.path.dirname(os.path.realpath(__file__))
os.chdir(script_folder)

# Installs
setuptools.setup(
    name='nuplan-devkit',
    version='1.2.2',
    author='The nuPlan team @ Motional',
    author_email='nuscenes@motional.com',
    description='Neuro-Symbolic Drive reasoning trace extraction for the nuPlan devkit.',
    url='https://github.com/zcxgi/nuplan-reason',
    python_requires='>=3.9',
    packages=setuptools.find_packages(script_folder, exclude=['*test', 'bazel-nuplan_devkit*', 'bazel-nuplan-devkit*']),
    package_data={'': ['*.json']},
    include_package_data=True,
    classifiers=[
        'Programming Language :: Python :: 3.9',
        'Operating System :: OS Independent',
        'License :: OSI Approved :: Apache Software License',
    ],
    entry_points={"console_scripts": ["nuplan_cli = nuplan.cli.nuplan_cli:main"]},
    license='Apache-2.0',
)
