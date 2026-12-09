"""Shared training components for new experiments; historical entrypoint remains pixel2.train."""
from .objectives import domain_ce, BalancedModel
from .step import synchronized_step
__all__=["domain_ce","BalancedModel","synchronized_step"]
