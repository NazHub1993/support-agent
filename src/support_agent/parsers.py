from pathlib import Path
import re

from bs4 import BeautifulSoup
from pydantic import BaseModel, ConfigDict, Field

import pdfplumber
from docx import Document

class ParsedDocument(BaseModel):
    """Normalized document returned by the parser"""

    model_config = ConfigDict(frozen=True)

    text : str
    source : str
    source_type:str
    metadata: dict [str,str]=Field(default_factory=dict)


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def parse_text(file_path:Path)->ParsedDocument:
    """Parse a UTF-8 text file"""
    file_path = Path(file_path)
    raw_text=file_path.read_text(encoding="utf-8-sig")

    return ParsedDocument(
        text=normalize_whitespace(raw_text),
        source=str(file_path.resolve()),
        source_type="txt"

    )

def extract_table(table) ->str:
    """Convert an HTML table into header aware text"""
    rows=table.find_all("tr")
    if not rows:
        return ""

    headers=[]
    for cell in rows[0].find_all(["th","td"],recursive=False):
        headers.append(cell.get_text(" ",strip=True))

    # headers = ["Customer tier", "Refund limit"]
    if not any(headers):
        return ""

    # Now I will extract the contents of table
    output = ["Table: "]
    
    for row in rows[1:]:
        values = []
        for cell in row.find_all(["th","td"],recursive=False):
            values.append(cell.get_text(" ",strip=True))

        if not any(values):
            continue
        fields=[]

        for index,value in enumerate(values):
            header = (
                headers[index]
                if index < len(headers) and headers[index]
                else f"Column {index + 1}"
            )
            fields.append(f"{header}: {value}")

        output.append("; ".join(fields))

    if len(output)==1:
        output.append("Headers: "+"; ".join(headers))

    return "\n".join(output)


def parse_html(file_path:Path)->ParsedDocument:
    """Extract HTML text and represent tables explicitly"""
    file_path=Path(file_path)
    raw_html=file_path.read_text(encoding="utf-8")

    soup=BeautifulSoup(raw_html,"html.parser")
    title=soup.title.get_text(" ",strip=True) if soup.title else ""

    # dropping unnecessary tags
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()

    # table_texts is an array where I am appending all the extracted text from table
    table_texts=[]
    for table in soup.find_all("table"):
        table_text=extract_table(table)
        if table_text:
            table_texts.append(table_text)

        table.decompose()

    body=soup.body if soup.body else soup
    body_text=body.get_text(separator="\n")
    body_text=normalize_whitespace(body_text)

    parts=[]
    if title:
        parts.append(f"Document Title:{title}")

    if body_text:
        parts.append(body_text)

    if table_texts:
        parts.extend(table_texts)

    return ParsedDocument(
        text="\n\n".join(parts),
        source=str(file_path.resolve()),
        source_type="html",
        metadata={"title": title},
    )

def parse_pdf(file_path:Path)->ParsedDocument:
    file_path=Path(file_path)
    pages=[]
    page_count=0

    with pdfplumber.open(file_path) as f:
        page_count=len(f.pages)

        for page_number,page in enumerate(f.pages,start=1):
            page_text=page.extract_text() or ""
            page_text=normalize_whitespace(page_text)
             
            if page_text:
                pages.append(f"[Page {page_number}]\n{page_text}")

    return ParsedDocument(
        text="\n\n".join(pages),
        source=str(file_path.resolve()),
        source_type="pdf",
        metadata={"page_count": str(page_count)}
    )


def parse_docx(file_path:Path)->ParsedDocument:
    file_path=Path(file_path)
    document=Document(file_path)
    parts=[]

    for paragraph in document.paragraphs:
        text=normalize_whitespace(paragraph.text)
        if text:
            parts.append(text)

    for table_index, table in enumerate(document.tables, start=1):
        rows = [
            [
                normalize_whitespace(cell.text)
                for cell in row.cells
            ]
            for row in table.rows
        ]

        if not rows:
            continue

        headers = rows[0]
        table_lines = [f"Table {table_index}:"]

        for row in rows[1:]:
            if not any(row):
                continue

            fields = []
            for column_index, value in enumerate(row):
                header = (
                    headers[column_index]
                    if column_index < len(headers) and headers[column_index]
                    else f"Column {column_index + 1}"
                )
                fields.append(f"{header}: {value}")

            table_lines.append("; ".join(fields))

        if len(table_lines) == 1:
            table_lines.append("Headers: " + "; ".join(headers))

        parts.append("\n".join(table_lines))
       
    return ParsedDocument(
        text="\n\n".join(parts),
        source=str(file_path.resolve()),
        source_type="docx",
        metadata={
            "paragraph_count": str(len(document.paragraphs)),
            "table_count": str(len(document.tables)),
        },
    )
