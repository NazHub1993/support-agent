from pathlib import Path
from support_agent.parsers import ParsedDocument
from support_agent.smart_parser import smart_parser
from support_agent.folder_loader import TraverseFolder

def main():
    result=smart_parser("data/raw/internal/supplier_terms.pdf")
    print(result)


    documents=TraverseFolder("data")
    print()
    print()
    print("The documents received by traversing folder:")
    print(documents)




if __name__ == "__main__":
    main()

