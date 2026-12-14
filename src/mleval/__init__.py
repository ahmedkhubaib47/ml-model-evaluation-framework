"""Machine learning model development and evaluation framework."""

from .data import Dataset, make_credit_dataset
from .experiment import ExperimentResult, run_experiment

__all__ = ["Dataset", "ExperimentResult", "make_credit_dataset", "run_experiment"]
__version__ = "0.1.0"
