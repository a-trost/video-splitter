"""Setup script for take_splitter."""

from setuptools import setup, find_packages

setup(
    name="take_splitter",
    version="0.1.0",
    description="Split video recordings into individual phrase attempts",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "openai>=1.0.0",
    ],
    extras_require={
        "local": ["openai-whisper"],
    },
    entry_points={
        "console_scripts": [
            "take-splitter=take_splitter.cli:main",
        ],
    },
)
