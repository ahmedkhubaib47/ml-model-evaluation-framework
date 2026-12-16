"""Machine learning model development and evaluation framework."""

from .data import Dataset, make_credit_dataset
from .datasets import load_german_credit, load_credit_card, load_public_dataset
from .experiment import ExperimentResult, run_experiment

__all__ = [
    "Dataset",
    "ExperimentResult",
    "load_credit_card",
    "load_german_credit",
    "load_public_dataset",
    "make_credit_dataset",
    "run_experiment",
]
__version__ = "0.2.0"
