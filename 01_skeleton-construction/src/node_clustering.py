from pathlib import Path
from collections import Counter

import pandas as pd

from . import config
from .text_normalization import normalize_phrase


def build_node_list(input_path, output_path):
    """
    Build node list from labeled candidates.
    Each node is a group of candidates with the same normalized text.

    - label: normalized_text (all lowercase, normalized)
    - node_category: majority category (excluding 'other' if possible)
    - node_role: majority role (upstream, downstream, both_or_unclear)
    - raw_variants: semicolon-separated original candidate_text variants
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(input_path)

    # Add normalized_text (this function should already lowercase and normalize)
    df["normalized_text"] = df["candidate_text"].apply(normalize_phrase)

    # Group by normalized_text
    groups = df.groupby("normalized_text")

    node_rows = []
    for idx, (norm_text, group) in enumerate(groups):
        if not norm_text:
            continue

        node_id = f"N{idx:04d}" # Zero padding

        # label: use normalized_text (already lowercase)
        label = norm_text

        # Representative original form (most frequent original candidate_text)
        candidate_counter = Counter(group["candidate_text"].tolist())
        representative_text = candidate_counter.most_common(1)[0][0]

        # Collect raw variants (original forms)
        raw_variants = sorted(set(group["candidate_text"].tolist()))
        raw_variants_str = ";".join(raw_variants)

        # Primary category by majority vote
        categories = [c for c in group["category"].tolist()]
        cat_counter = Counter(categories)

        # Remove "other" if possible
        if config.CATEGORY_OTHER in cat_counter and len(cat_counter) > 1:
            del cat_counter[config.CATEGORY_OTHER]
        node_category = cat_counter.most_common(1)[0][0]

        # Primary role by majority vote (if role column exists)
        if "role" in group.columns:
            roles = [r for r in group["role"].tolist()]
            role_counter = Counter(roles)
            node_role = role_counter.most_common(1)[0][0]
        else:
            node_role = config.ROLE_BOTH_UNCLEAR

        # Sum occurrences and union doc_ids
        total_occ = group["total_occurrences"].sum()
        all_doc_ids = []
        for doc_ids_str in group["doc_ids"].tolist():
            if isinstance(doc_ids_str, str):
                all_doc_ids.extend(doc_ids_str.split(";"))
        doc_freq = len(set(all_doc_ids))

        node_rows.append(
            {
                "node_id": node_id,
                "label": label,  # lowercase, normalized
                "normalized_text": norm_text, # e.g., adaptation (lowercase, normalized)
                "representative_text": representative_text, # Adaptation
                "node_category": node_category,
                "node_role": node_role,
                "raw_variants": raw_variants_str, # Adaptation, Adaptations
                "total_occurrences": int(total_occ),
                "doc_freq": int(doc_freq),
            }
        )

    node_df = pd.DataFrame(node_rows)
    node_df.to_csv(output_path, index=False)
    print(f"Saved node list to {output_path}")


if __name__ == "__main__":
    build_node_list()
