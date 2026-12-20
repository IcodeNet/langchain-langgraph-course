"""The course's fake chat model, importable from the repository's tests.

The implementation lives in `src/course_support/fakes.py` so that it is installed with `pip install -e .` and
every lesson's tests can import it, wherever Icode Workshop copies them.
"""

from course_support.fakes import ScriptedChatModel, scripted, tool_call_message

__all__ = ["ScriptedChatModel", "scripted", "tool_call_message"]
