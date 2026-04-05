# OpenAI labeling for nodes (Loss / Damage / Adaptation) with dotenv.
# Reads nodes JSONL, adds openai_label and label_confidence, and writes back.

import os
import time
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

from src import config
from src.utils.io_utils import read_jsonl, write_jsonl
from src.utils.logging_utils import log_info

SYSTEM_PROMPT = ("You are a climate policy and climate risk expert. Your task is to judge whether a given phrase from a scientific or policy document represents a climate-related variable or indicator about loss, damage, or adaptation.\n"
        "\n"
        "You must not invent new terms. Only judge the given candidate phrase candidate_text itself, optionally using the sample_context.\n"
        "\n"
        "The allowed categories are as follows.\n"
        "- loss: variables about irreversible harm caused by climate change, for example, "
        "through the complete destruction or permanent reduction in the functioning of assets, infrastructure, or resources, the complete submergence of "
        "small island nations due to sea-level rise, the irreversible extinction of a species, or the permanent loss of cultural heritage sites due erosion caused by extreme weather events."
        "Variables are irreversible and non-substitutable, such as life, species (biodiversity), land, culture, etc."
        # "Variables are discrete, which can be represented by 1 (something exists) or 0 (something has gone). "
        "For example, variables include mortality, income loss, crop yield loss, biodiversity loss, welfare loss.\n"
        "- damage: variables about harmful effects and costs associated with climate change that can be "
        "quantified and potentially compensated (including economic, social, and environmental costs). "
        "Variables are temporary or partially reversible, and it often involves repair, restoration, or compensation, for example, the destruction of infrastructure by hurricanes, economic losses due to crop failure caused by drought, or the costs of relocating coastal communities due to erosion and rising sea levels."
        "Variables include substitutable matters, such as artificial capital, financial assets, etc."
        # "Variables are continuous, which can be represented as continuous value from 0 to 1."
        "For example, variables include physical damages to assets or infrastructure caused by climate hazards, such as infrastructure damage, housing damage, property damage, damaged roads, damaged crops. \n"
        "- adaptation: variables about the process of adjustment to actual or expected climate and its effects, in order to moderate harm or exploit beneficial opportunities." 
        "In natural systems, adaptation is the process of adjustment to actual climate and its effects; human intervention may facilitate adjustment to expected climate and its effects."
        "The costs of measures to be taken in the future are not included. For example, the costs of mitigation and adaptation, as well as the costs of behavioral change, are not included. \n"
        "- other: anything else.\n\n"
        "If a phrase could be seen as both loss and damage, choose the single category that best reflects how the phrase is most commonly used as a variable:\n"
        "- Use the loss category when it mostly captures reductions or welfare losses, health losses, or economic losses.\n"
        "- Use the damage category when it mostly captures physical damage to assets, buildings, or infrastructure.\n\n"
        )

USER_TMPL = """Categorize the following term into one of: {cats}.
Return a JSON object with fields: label (one of {cats}) and confidence (0-1).
Term: "{term}"
"""

def _parse_json_from_text(text: str):
    # Extract JSON object from model output
    try:
        # If the response is pure JSON, parse directly
        return json.loads(text)
    except Exception:
        # Otherwise find the first {...} block
        import re
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None

def label_nodes_with_openai(nodes_jsonl_path: Path, out_jsonl_path: Path):
    # Load nodes, call OpenAI API in batches, write updated nodes
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in .env")
    client = OpenAI(api_key=api_key)

    nodes = read_jsonl(nodes_jsonl_path)
    labeled_nodes = []
    batch = []
    for n in nodes:
        batch.append(n)
        if len(batch) >= config.LABELING_BATCH_SIZE:
            labeled_nodes.extend(_label_batch(client, batch))
            batch = []
            time.sleep(0.5)
    if batch:
        labeled_nodes.extend(_label_batch(client, batch))

    write_jsonl(labeled_nodes, out_jsonl_path)
    log_info(f"Wrote labeled nodes: {out_jsonl_path} (nodes={len(labeled_nodes)})")

def _label_batch(client, batch):
    out = []
    for n in batch:
        term = n.get("canonical_text", "")
        user_prompt = USER_TMPL.format(term=term, cats=", ".join(config.LABEL_CATEGORIES))
        resp = client.chat.completions.create(
            model=config.OPENAI_MODEL,
            seed=1234,
            max_completion_tokens=config.OPENAI_MAX_TOKENS,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ]
        )
        content = resp.choices[0].message.content
        js = _parse_json_from_text(content) or {"label": None, "confidence": 0.5}
        n["node_category"] = js.get("label")
        try:
            n["label_confidence"] = float(js.get("confidence", 0.5))
        except Exception:
            n["label_confidence"] = 0.5
        out.append(n)
    return out

if __name__ == "__main__":
    # Example CLI usage:
    # python -m src.labeling.openai_node_labeling /path/nodes.jsonl /path/labeled_nodes.jsonl
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m src.labeling.openai_node_labeling <nodes_jsonl> <out_nodes_jsonl>")
        sys.exit(1)
    label_nodes_with_openai(Path(sys.argv[1]), Path(sys.argv[2]))
