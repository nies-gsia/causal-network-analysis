# Use OpenAI API to flag unique candidate phrases according to inclusion & exclusion criteria.

import json
import math
from pathlib import Path

import pandas as pd

from . import config
from .utils_openai import chat_json


def build_flag_system_prompt():
    """
    System prompt for flagging unique candidate phrases:
    The model decides whether each candidate_text is included (flag = 1) or excluded (flag = 0) based on predefined rules.
    """
    text = (
        "You assist with selecting variable names from climate-related documents.\n"
        "You receive short noun phrases (candidate_text) and must decide whether each phrase "
        "should be INCLUDED (flag = 1) as a meaningful variable, or EXCLUDED (flag = 0).\n\n"
        "Inclusion rules (flag = 1):\n"
        "- Include reasonably specific variables or phenomena related to:\n"
        "  (a) natural hazards, climate or ecosystem states or changes"
        "    (e.g., heatwave, drought, flood, sea-level rise, crop yield, crop production, biodiversity, coastal erosion, desertification, soil moisture deficit, temperature anomaly, ocean acidification, land use change, thawing permafrost, ice sheet disintegration, changes in atmospheric circulation),\n"
        "  (b) social outcomes and socio-economic conditions"
        "    (e.g., mortality, heat-related mortality, morbidity, hospital admission, GDP, undernutrition, displacement, migration, resettlement, unemployment, labour productivity, labor demand, poverty, inequality, food insecurity, water insecurity, school attendance, learning loss, mental health impacts, social conflict, livelihood),\n"
        "  (c) concrete name of adaptation or mitigation policies, interventions, or actions"
        "    (e.g., social safety net, adaptive social protection, cash transfer program, insurance scheme, disaster risk financing, early warning system, flood protection infrastructure, irrigation system, cooling center, air conditioning, green infrastructure, emission trading scheme, carbon tax, seawall).\n"
        "- Include other specific variables"
        "    (e.g., tourism, recreation, resilience, hydropower) \n"
        "\n"
        "Exclusion rules (flag = 0):\n"
        "- Exclude broad concepts / abstract nouns that are too generic without clear subject or object / generic nouns without modifiers \n"
        "- Examples to be excluded: adaptation, maladaptation, adaptation plan, adaptation action, anticipatory action, adaptation limit, economic loss, non-economic loss, climate service, extreme weather, climate variability, fire risk, climate change, climate change impact, global warming, gwl, climate shock, disturbance, environmental change, sustainability, sustainable development, human health, ecosystems, developing country, previous work, hazard, disease, disaster, study, results, land, grassland, savanna, forest, trees, people, households, population, area, region, port, delta, rain, aedes, justice, conservation, exposure, phenology, intervention, vulnerability, age, abundance, environment, agriculture, productivity, capita, debt, cost, risk, injury, action, incidence, elevation, decline, shock, protection, cooperation, threats, consumption, deaths, policies, impacts, issues, challenges, opportunities, diversity, diversification, business, disease, market, preparedness, war, insecurity, price.\n"
        "\n"
        "Output format:\n"
        "- Always respond with a single JSON object with the key 'results'.\n"
        "- 'results' must be a list of objects, each with:\n"
        "    - 'candidate_id': the id provided in the prompt,\n"
        "    - 'flag': 1 if the phrase should be included, 0 otherwise.\n"
        "Example output:\n"
        "{\n"
        '  \"results\": [\n'
        '    {\"candidate_id\": 123, \"flag\": 1},\n'
        '    {\"candidate_id\": 124, \"flag\": 0}\n'
        "  ]\n"
        "}\n"
        "Do not include any explanation text. Return only valid JSON."
    )
    return text


def build_flag_user_prompt(rows):
    """
    User prompt for a batch of candidate phrases:
    rows: list of dicts with keys:
        - candidate_id
        - candidate_text
    \n\nIMPORTANT: Respond with a single valid JSON object only.
    No explanations, no markdown code fences, no trailing commas.
    """
    lines = []
    lines.append("Decide flag = 1 or 0 for each candidate according to the rules.")
    lines.append(
        "Return JSON with the shape "
        '{"results": [{"candidate_id": ..., "flag": 0 or 1}, ...]}.'
    )
    lines.append("")
    lines.append("Candidates:")
    for r in rows:
        cid = r["candidate_id"]
        text = str(r["candidate_text"]).strip()
        # Truncate very long phrases just in case
        if len(text) > 200:
            text = text[:200]
        lines.append(f"- candidate_id={cid}, text=\"{text}\"")
    return "\n".join(lines)


def parse_flag_response(data):
    """
    Parse JSON response from the model (already loaded by chat_json).

    Expected structure:
        {
          "results": [
            {"candidate_id": ..., "flag": 0 or 1},
            ...
          ]
        }

    Returns:
        dict mapping candidate_id -> flag (int 0 or 1).
    """
    if not isinstance(data, dict): # whether data is dictionary
        return {}

    results = data.get("results", [])
    mapping = {}
    for item in results:
        cid = item.get("candidate_id")
        flag = item.get("flag")
        if cid is None:
            continue
        try:
            flag_int = int(flag)
        except Exception:
            # If the model outputs something invalid, default to 0
            flag_int = 0
        mapping[cid] = flag_int
    return mapping


def flag_candidates_from_excel(input_path, output_path, batch_size):
    """
    Read candidate_unique.xlsx, call LLM in batches to decide flag (1 or 0), and save a new Excel file with updated flag values.
    Input Excel is expected to have at least:
        - candidate_id
        - candidate_text
        - flag  (initially 0 for all rows)
    The output Excel will have the same columns, with flag updated to 1 or 0.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(input_path)

    # Work only on rows where flag == 0 (here all rows are 0 in our case)
    df_for_label = df[df["flag"] == 0].copy()

    total = len(df_for_label)

    print(f"Total rows to label: {total}")
    print(f"Batch size: {batch_size}")

    system_prompt = build_flag_system_prompt()

    results = {}
    num_batches = math.ceil(total / batch_size)

    for batch_idx, start in enumerate(range(0, total, batch_size), start=1):
        end = min(start + batch_size, total)
        batch_df = df_for_label.iloc[start:end]
        rows = batch_df[["candidate_id", "candidate_text"]].to_dict(orient="records")

        print(
            f"[flag_candidates] Processing batch {batch_idx}/{num_batches} "
            f"(rows {start}–{end - 1})"
        )

        user_prompt = build_flag_user_prompt(rows) # building user prompt per rows
        data = chat_json(system_prompt, user_prompt) # data is loaded json

        mapping = parse_flag_response(data) # mapping is dictionary

        # Merge mapping into results
        for cid, flag in mapping.items():
            results[cid] = flag

        print(
            f"[flag_candidates] Finished batch {batch_idx}/{num_batches} "
            f"(labeled {len(results)} candidates so far)"
        )

    # Create a small DataFrame from results and merge back to the full df
    if results:
        flag_df = pd.DataFrame(
            [{"candidate_id": cid, "flag_new": flag} for cid, flag in results.items()]
        )
        merged = df.merge(flag_df, on="candidate_id", how="left")

        # Where flag_new is not null, overwrite flag; otherwise keep original
        merged["flag"] = merged["flag_new"].fillna(merged["flag"]).astype(int)
        merged = merged.drop(columns=["flag_new"])
    else:
        merged = df

    merged.to_excel(output_path, index=False)
    print(f"Saved flagged candidates to {output_path}")


if __name__ == "__main__":
    flag_candidates_from_excel()
