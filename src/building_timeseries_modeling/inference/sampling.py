"""ResStock population used by the hourly predictors."""

from ..resstock.sampling import Sampler as ResStockSampler
from .buildings import _PAPER_EXCLUSIONS


class Sampler(ResStockSampler):
    """Sample households without electric vehicles or photovoltaic systems.

    The two ownership labels are evidence, so related characteristics retain
    their conditional distributions. For unrestricted ResStock sampling use
    the sampler from building_timeseries_modeling.resstock.sampling.
    """

    _required = dict.fromkeys(_PAPER_EXCLUSIONS, "No")
