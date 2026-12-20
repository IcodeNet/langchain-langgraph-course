"""The course's fake chat model and fake embeddings, importable from the repository's tests.

The implementation lives in `src/course_support/fakes.py` so that it is installed with `pip install -e .` and
every lesson's tests can import it, wherever Icode Workshop copies them.
"""

from course_support.fakes import BagOfWordsEmbeddings, ScriptedChatModel, scripted, tool_call_message

__all__ = ["BagOfWordsEmbeddings", "ScriptedChatModel", "scripted", "tool_call_message"]
