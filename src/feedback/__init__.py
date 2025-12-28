"""
Feedback generation module.
"""

from .llm_feedback import FeedbackGenerator, generate_feedback_for_predictions

__all__ = ['FeedbackGenerator', 'generate_feedback_for_predictions']
