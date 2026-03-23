# Use OpenAI API to label candidates with climate-related categories.

import json
from pathlib import Path

import pandas as pd

from . import config
from .utils_openai import chat_json


def build_system_prompt():
    """
    System prompt for labeling climate-related variables
    """
    text = (
        "You are a climate policy and climate risk expert. Your task is to judge whether a given phrase from a scientific or policy document represents a climate-related variable or indicator about loss, damage, or adaptation.\n"
        "\n"
        "You must not invent new terms. Only judge the given candidate phrase candidate_text itself, optionally using the sample_context.\n"
        "\n"
        "The allowed categories are as follows.\n"
        f"- {config.CATEGORY_LOSS}: variables about irreversible harm caused by climate change, for example, "
        "through the complete destruction or permanent reduction in the functioning of assets, infrastructure, or resources, the complete submergence of "
        "small island nations due to sea-level rise, the irreversible extinction of a species, or the permanent loss of cultural heritage sites due erosion caused by extreme weather events."
        "Variables are irreversible and non-substitutable, such as life, species (biodiversity), land, culture, etc."
        # "Variables are discrete, which can be represented by 1 (something exists) or 0 (something has gone). "
        "For example, variables include mortality, income loss, crop yield loss, biodiversity loss, welfare loss.\n"
        f"- {config.CATEGORY_DAMAGE}: variables about harmful effects and costs associated with climate change that can be "
        "quantified and potentially compensated (including economic, social, and environmental costs). "
        "Variables are temporary or partially reversible, and it often involves repair, restoration, or compensation, for example, the destruction of infrastructure by hurricanes, economic losses due to crop failure caused by drought, or the costs of relocating coastal communities due to erosion and rising sea levels."
        "Variables include substitutable matters, such as artificial capital, financial assets, etc."
        # "Variables are continuous, which can be represented as continuous value from 0 to 1."
        "For example, variables include physical damages to assets or infrastructure caused by climate hazards, such as infrastructure damage, housing damage, property damage, damaged roads, damaged crops. \n"
        f"- {config.CATEGORY_ADAPTATION}: variables about the process of adjustment to actual or expected climate and its effects, in order to moderate harm or exploit beneficial opportunities." 
        "In natural systems, adaptation is the process of adjustment to actual climate and its effects; human intervention may facilitate adjustment to expected climate and its effects."
        "The costs of measures to be taken in the future are not included. For example, the costs of mitigation and adaptation, as well as the costs of behavioral change, are not included. \n"
        f"- {config.CATEGORY_OTHER}: anything else.\n\n"
        "If a phrase could be seen as both loss and damage, choose the single category that best reflects how the phrase is most commonly used as a variable:\n"
        "- Use the loss category when it mostly captures reductions or welfare losses, health losses, or economic losses.\n"
        "- Use the damage category when it mostly captures physical damage to assets, buildings, or infrastructure.\n\n"
        "In addition, you must assign an upstream/downstream role to each candidate:\n"
        "- 'upstream' for drivers, hazards, exposures, vulnerabilities, or policy and measure inputs that are causes in a causal chain.\n"
        "- 'downstream' for outcomes or consequences such as impacts, losses, damages, or adaptation results.\n"
        "- 'both_or_unclear' if the phrase could reasonably be both, or if the role is not clear.\n\n"
        "Output format:\n"
        "- Always respond with a single JSON object with the key 'results'.\n"
        "- 'results' must be a list of objects, each with:\n"
        "    - 'candidate_id': the id provided in the prompt,\n"
        "    - 'category': one of the allowed categories,\n"
        "    - 'role': 'upstream', 'downstream', or 'both_or_unclear'.\n\n"
        "Example output:\n"
        "{\n"
        '  \"results\": [\n'
        '    {\"candidate_id\": 123, \"category\": \"loss\", \"role\": \"downstream\"},\n'
        '    {\"candidate_id\": 124, \"category\": \"other\", \"role\": \"both_or_unclear\"}\n'
        "  ]\n"
        "}\n"
        "Do not include any explanation text. Return only valid JSON."
    )
    return text


def build_user_prompt(batch):
    """
    User prompt for a batch of candidates
    batch: list of dicts with keys:
        candidate_id, candidate_text, sample_context
    """
    items = []
    for item in batch:
        entry = {
            "candidate_id": item["candidate_id"],
            "candidate_text": item["candidate_text"],
            "sample_context": item["sample_context"],
        }
        items.append(entry)

    obj = {"candidates": items}
    prompt = (
        "Here is a list of candidate phrases with short context. "
        "Judge each candidate as described in the system message. "
        "Return JSON with a 'results' list, where each result has: "
        "candidate_id, is_relevant, category, role.\n\n"
        f"{json.dumps(obj, ensure_ascii=False)}"
    )
    return prompt


def label_candidates(input_path, output_path):
    """
    Label candidates with OpenAI and save results.
    Input: candidates_unique (Excel)
    Output: candidates_labeled (Excel)
    We only send the top-K candidates (by total_occurrences) to the LLM, where K is config.LLM_CANDIDATE_TOP_K.
    The other candidates will have NaN in is_relevant, category, and role.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(input_path)

    # Decide how many candidates to send to LLM
    top_k = getattr(config, "LLM_CANDIDATE_TOP_K", None)

    if top_k is not None and top_k > 0:
        if "total_occurrences" in df.columns:
            df_for_label = df.sort_values("total_occurrences", ascending=False).head(top_k).copy()
        else:
            # Fallback: just take the first K rows
            df_for_label = df.head(top_k).copy()
        print(
            f"[label_candidates] Using top {len(df_for_label)} candidates for LLM "
            f"(LLM_CANDIDATE_TOP_K={top_k})",
            flush=True,
        )
    else:
        df_for_label = df.copy()
        print(
            "[label_candidates] LLM_CANDIDATE_TOP_K is None or 0; "
            "labeling all candidates.",
            flush=True,
        )

    system_prompt = build_system_prompt()
    batch_size = config.LLM_CANDIDATE_BATCH_SIZE

    results = []

    total = len(df_for_label)
    if total == 0:
        print("[label_candidates] No candidates to label (after top-K filter).")
        return

    num_batches = (total + batch_size - 1) // batch_size
    print(
        f"[label_candidates] Total candidates to label: {total}, "
        f"batch_size: {batch_size}, num_batches: {num_batches}",
        flush=True,
    )

    processed = 0

    # Iterate only over df_for_label (top-K or all)
    for batch_idx, start in enumerate(range(0, total, batch_size), start=1):
        end = min(start + batch_size, total)
        batch_df = df_for_label.iloc[start:end]

        print(
            f"[label_candidates] Processing batch {batch_idx}/{num_batches} "
            f"(rows {start}–{end - 1})",
            flush=True,
        )

        batch = []
        for _, row in batch_df.iterrows():
            batch.append(
                {
                    "candidate_id": row["candidate_id"],
                    "candidate_text": str(row["candidate_text"]),
                    "sample_context": str(row["sample_context"])[:1000],
                }
            )

        user_prompt = build_user_prompt(batch)
        data = chat_json(system_prompt, user_prompt)

        if "results" not in data:
            raise ValueError("OpenAI response JSON does not contain 'results' key.")

        for res in data["results"]:
            candidate_id = res.get("candidate_id")
            category = res.get("category")
            role = res.get("role")

            if category not in config.ALLOWED_NODE_CATEGORIES:
                category = config.CATEGORY_OTHER

            # If role is missing or invalid, fall back to both_or_unclear
            allowed_roles = getattr(
                config,
                "ALLOWED_NODE_ROLES",
                ["upstream", "downstream", "both_or_unclear"],
            )
            if role not in allowed_roles:
                role = config.ROLE_BOTH_UNCLEAR

            results.append(
                {
                    "candidate_id": candidate_id,
                    "category": category,
                    "role": role,
                }
            )

        processed = end
        print(
            f"[label_candidates] Finished batch {batch_idx}/{num_batches} "
            f"(processed {processed}/{total})",
            flush=True,
        )

    # Merge labels back to full df (others remain NaN)
    res_df = pd.DataFrame(results)
    merged = df.merge(res_df, on="candidate_id", how="left")

    merged.to_excel(output_path, index=False)
    print(f"[label_candidates] Saved labeled candidates to {output_path}", flush=True)


if __name__ == "__main__":
    label_candidates()
