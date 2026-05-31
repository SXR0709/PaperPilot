"""Tool registration entrypoint."""

from backend.harness.tool_runtime import register
from backend.tools.ask_user import AskUserInput, ask_user
from backend.tools.base import configure_tools, get_context, reset_context
from backend.tools.create_folder import CreateFolderInput, create_folder
from backend.tools.delete_file import DeleteFileInput, delete_file
from backend.tools.list_papers import ListPapersInput, list_papers
from backend.tools.move_file import MoveFileInput, move_file
from backend.tools.read_chunks import ReadChunksInput, read_chunks
from backend.tools.read_paper import ReadPaperInput, read_paper
from backend.tools.search_papers import SearchPapersInput, search_papers
from backend.tools.write_file import WriteFileInput, write_file


TOOL_DESCRIPTIONS = {
    "list_papers": "列出指定路径下所有已上传论文的元数据列表。当你需要了解当前有哪些论文可用、确认某篇论文是否存在、或获取 paper_id 供其他工具使用时调用。",
    "read_paper": "当你已经明确知道要读哪篇论文、读哪个部分时使用。直接返回指定章节的完整、有序内容。",
    "search_papers": "语义检索论文内容。当你有问题或概念想查找，但不确定答案在哪篇论文、哪个位置时使用。",
    "read_chunks": "按 chunk_id 精确读取完整原文。当 search_papers 的 preview 不够时，用它展开候选片段。",
    "move_file": "移动单个文件到指定目标路径。此操作需要用户确认后才会执行。",
    "create_folder": "在指定路径创建新文件夹。此操作需要用户确认后才会执行。",
    "delete_file": "删除指定文件。此操作不可逆，需要用户确认后才会执行。",
    "write_file": "将内容写入文件。支持创建新文件、覆盖已有文件或追加内容。此操作需要用户确认后才会执行。",
    "ask_user": "当你对用户意图不确定、任务描述模糊、或需要用户提供关键信息才能继续时，主动向用户提问。",
}


def register_all_tools() -> None:
    register(list_papers, ListPapersInput, TOOL_DESCRIPTIONS["list_papers"])
    register(read_paper, ReadPaperInput, TOOL_DESCRIPTIONS["read_paper"])
    register(search_papers, SearchPapersInput, TOOL_DESCRIPTIONS["search_papers"])
    register(read_chunks, ReadChunksInput, TOOL_DESCRIPTIONS["read_chunks"])
    register(move_file, MoveFileInput, TOOL_DESCRIPTIONS["move_file"])
    register(create_folder, CreateFolderInput, TOOL_DESCRIPTIONS["create_folder"])
    register(delete_file, DeleteFileInput, TOOL_DESCRIPTIONS["delete_file"])
    register(write_file, WriteFileInput, TOOL_DESCRIPTIONS["write_file"])
    register(ask_user, AskUserInput, TOOL_DESCRIPTIONS["ask_user"])


__all__ = [
    "configure_tools",
    "get_context",
    "reset_context",
    "register_all_tools",
]
