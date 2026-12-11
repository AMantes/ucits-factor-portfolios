"""factorgrowth: factor loadings, expected returns and optimal allocations across UCITS factor ETFs."""
from .data import Dataset, load_data
from .model import Model, build_model, load_config, validate_config
from .optimize import OBJECTIVES, entry_gaps, growth, max_growth, max_sharpe, min_variance, solve
from .regress import ols
from .simulation import simulate
from .uncertainty import draw_parameters, growth_matrix, horizon_outcomes

__version__ = "0.4.0"
__all__ = ["Dataset", "load_data", "Model", "build_model", "load_config", "validate_config", "OBJECTIVES", "entry_gaps",
           "growth", "max_growth", "max_sharpe", "min_variance", "solve", "ols", "simulate", "draw_parameters",
           "growth_matrix", "horizon_outcomes"]
