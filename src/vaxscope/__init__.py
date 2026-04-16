"""
VaxScope - Machine Learning-Driven Immunogenicity Analysis
with Correlates of Protection Discovery
"""

from vaxscope.pipeline import VaxScopePipeline
from vaxscope.config.settings import VaxScopeConfig
from vaxscope.core.models import AnalysisResult

__version__ = "1.2.1"
__all__ = ["VaxScopePipeline", "VaxScopeConfig", "AnalysisResult"]
