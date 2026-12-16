from pathlib import Path

from support_agent.parsers import ParsedDocument
from support_agent.smart_parser import smart_parser

SUPPORTED_EXTENSIONS=[".txt",".docx",".pdf",".html",".htm"]

def TraverseFolder(folder_path:Path)->list[ParsedDocument]:
    """Recursively find and parse supported documents in a folder"""

    folder_path=Path(folder_path)

    if not folder_path.is_dir():
        raise NotADirectoryError(f"Folder not found {folder_path}")

    documents=[] #This is the list of parsed documents

    for file_path in folder_path.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        
        document=smart_parser(file_path)
        documents.append(document)

    return documents

    