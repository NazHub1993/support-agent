import hashlib
import json
import sys
from pathlib import Path

from support_agent.chunking import chunk_documents
from support_agent.config import get_settings
from support_agent.smart_parser import smart_parser      
from support_agent.pinecone_store import delete_namespace, delete_source, ensure_indexes, index_chunks

settings = get_settings()
namespace = settings.pinecone_namespace

DATA_DIR = Path("data")
STATE_FILE = Path("ingest_state.json")    # remembers {resolved_file_path: hash}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {}


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2))


def ingest_file(path):
    """Parse, chunk and index ONE file."""
    document = smart_parser(path)              # one ParsedDocument, not a list
    chunks = chunk_documents([document])
    index_chunks(chunks)
    print(f"   indexed {len(chunks)} chunks")


def delete_file_chunks(source):
    """Remove every chunk that came from this file.

    `source` must be the full resolved path, because that is what the parsers
    store as each chunk's "source" (and what its Pinecone id prefix is built from)."""
    deleted = delete_source(source)
    print(f"   removed {deleted} old chunks")


def start_fresh():
    """First run: no state file, so rebuild the namespace from scratch."""
    if not sys.stdin.isatty():
        # A scheduled run has nobody to type YES. Never wipe the index unattended.
        print("No state file found and no interactive terminal. Run this script once "
              "manually to do the first full build, then schedule it.")
        sys.exit(1)

    answer = input(f'No state file found. This deletes everything in Pinecone namespace '
                   f'"{namespace}" and rebuilds it. Type YES to continue: ')
    if answer != "YES":
        print("Cancelled")
        return False

    ensure_indexes()                 # creates the dense and sparse indexes on first use
    delete_namespace(namespace)
    return True


def sync_data():
    old_state = load_state()
    new_state = {}

    if not old_state:
        if not start_fresh():
            return

    for path in DATA_DIR.rglob("*"):
        if not path.is_file():
            continue

        key = str(path.resolve())                    # same value the parsers store as "source"
        current_hash = file_hash(path)

        if key not in old_state:                     # new file
            print(f"NEW: {path.name}")
            ingest_file(path)
        elif old_state[key] != current_hash:         # changed file
            print(f"CHANGED: {path.name}")
            delete_file_chunks(key)
            ingest_file(path)
        else:                                        # unchanged file
            print(f"SKIP: {path.name}")

        new_state[key] = current_hash

    for key in old_state:                            # deleted files
        if key not in new_state:
            print(f"DELETED: {Path(key).name}")
            delete_file_chunks(key)

    save_state(new_state)
    print("Sync finished")


if __name__ == "__main__":
    sync_data()
