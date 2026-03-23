# Export per-document edge and node JSONLs with doc_id kept intact.
# This script assumes edges already include doc_id in each record.

from pathlib import Path
from collections import defaultdict

from src.utils.io_utils import read_jsonl, write_jsonl
from src.utils.logging_utils import log_info

def split_by_doc_id(edges_jsonl_path: Path, nodes_jsonl_path: Path, edges_out_dir: Path, nodes_out_dir: Path):
    # Read aggregated edges and nodes, split into per-doc files
    edges = read_jsonl(edges_jsonl_path)
    nodes = read_jsonl(nodes_jsonl_path)
    doc_to_edges = defaultdict(list)
    doc_to_nodes = defaultdict(list)

    for e in edges:
        doc_id = e.get("doc_id", "unknown_doc")
        doc_to_edges[doc_id].append(e)
    # Nodes might not have doc_id; attach all to "global" or infer doc_id if present
    for n in nodes:
        doc_id = n.get("doc_id", "global")
        doc_to_nodes[doc_id].append(n)

    for doc_id, items in doc_to_edges.items():
        out_path = edges_out_dir / f"edge_list_{doc_id}.jsonl"
        write_jsonl(items, out_path)
        log_info(f"Wrote: {out_path} (edges={len(items)})")

    for doc_id, items in doc_to_nodes.items():
        out_path = nodes_out_dir / f"node_list_{doc_id}.jsonl"
        write_jsonl(items, out_path)
        log_info(f"Wrote: {out_path} (nodes={len(items)})")

if __name__ == "__main__":
    # Example CLI usage:
    # python -m src.graph.export_jsonl /path/edges.jsonl /path/nodes.jsonl /path/out_edges_dir /path/out_nodes_dir
    import sys
    if len(sys.argv) < 5:
        print("Usage: python -m src.graph.export_jsonl <edges_jsonl> <nodes_jsonl> <edges_out_dir> <nodes_out_dir>")
        sys.exit(1)
    split_by_doc_id(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
