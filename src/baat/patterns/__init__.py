"""Chart patterns from causal swings, and a study of how accurate they are."""

from .detectors import PATTERNS, detect, double_patterns, head_shoulders, springs
from .study import PatternStudy, outcomes, pattern_study

__all__ = ["PATTERNS", "detect", "double_patterns", "head_shoulders", "springs",
           "PatternStudy", "outcomes", "pattern_study"]
