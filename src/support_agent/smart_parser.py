from pathlib import Path
from support_agent.parsers import (ParsedDocument,parse_text,parse_html,parse_pdf,parse_docx)

def smart_parser(file_path:Path) -> ParsedDocument:
    
    file_path=Path(file_path)
    ext=file_path.suffix.lower()

    if not file_path.is_file():
        raise FileNotFoundError(f"File not found {file_path}")

    if ext == ".txt":
        return parse_text(file_path)

    elif ext == ".docx":
        return parse_docx(file_path)

    elif ext == ".pdf":
        return parse_pdf(file_path)

    elif ext in [".html",".htm"]:
        return parse_html(file_path)

    else:
        raise ValueError(f"Unsupported File Extension: {ext}")