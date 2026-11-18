"""Chart patterns from causal swings, and a study of how accurate they are."""

from .detectors import PATTERNS, detect, double_patterns, head_shoulders, springs
from .shapes import converging, cup_and_handle, flags
from .study import PatternStudy, outcomes, pattern_study

__all__ = ["PATTERNS", "detect", "double_patterns", "head_shoulders", "springs",
           "cup_and_handle", "flags", "converging",
           "PatternStudy", "outcomes", "pattern_study"]
