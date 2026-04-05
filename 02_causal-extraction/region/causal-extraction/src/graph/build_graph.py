# Build a combined edge list from intra-sentence edges and inter-sentence links.
# Also compute basic degree stats for nodes later in export step if needed.

from pathlib import Path

from src.utils.io_utils import read_jsonl, write_jsonl
from src.utils.logging_utils import log_info
from src import config

def build_edge_list(intra_edges_jsonl: Path, inter_links_jsonl: Path, out_edges_jsonl: Path):
    # Combine edges and filter by confidence threshold
    edges = []
    if intra_edges_jsonl.exists():
        edges.extend(read_jsonl(intra_edges_jsonl))
    if inter_links_jsonl and inter_links_jsonl.exists():
        edges.extend(read_jsonl(inter_links_jsonl))

    filtered = [e for e in edges if float(e.get("confidence", 0.0)) >= config.EDGE_CONF_MIN_EXPORT]
    write_jsonl(filtered, out_edges_jsonl)
    log_info(f"Wrote combined edge list: {out_edges_jsonl} (edges={len(filtered)})")

if __name__ == "__main__":
    # Example CLI usage:
    # python -m src.graph.build_graph /path/intra_edges.jsonl /path/inter_links.jsonl /path/out_edges.jsonl
    import sys
    if len(sys.argv) < 4:
        print("Usage: python -m src.graph.build_graph <intra_edges_jsonl> <inter_links_jsonl> <out_edges_jsonl>")
        sys.exit(1)
    build_edge_list(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
