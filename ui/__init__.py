"""
UI module for enhanced Gradio interface.

This module provides the user interface components and enhanced
chat interface with evaluation metrics and configuration controls.
"""

from .chat_interface import ChatInterface
from .components import UIComponents

__all__ = ["ChatInterface", "UIComponents"]
