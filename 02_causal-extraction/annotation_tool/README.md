# Aggregating the Water assessments

Run the following command from the repository root with Python 3.11 or later and pandas 2.2 or later.

~~~sh
python 02_causal-extraction/annotation_tool/aggregate.py --out water_results
~~~

By default the script reads [the Water edge list and judgments](../region/causal-extraction/data/outputs/validation/water_final_evaluation/README.md). To read a copy of these files elsewhere, pass its directory with `--water-dir`.

This is an English adaptation of the aggregation script used in the study. The reader for the public CSV files reconstructs the local and main-text judgments from the evidence locations. The original annotation exports already contain those judgments. Both input formats use the same voting and agreement calculations.

## Output

The script writes five CSV files to the output directory. Running the command again replaces files with the same names.

| File | Contents |
| --- | --- |
| `merged_judgements.csv` | One row per assessment, including the labels for all three scopes. |
| `agreement.csv` | Initial agreement and Cohen's kappa for each pair of readers, plus overall agreement and Fleiss's kappa. |
| `disagreements.csv` | Initial disagreements, one row per edge and disputed scope. |
| `final_labels.csv` | Votes, decision status and final label for each edge and scope. |
| `summary.csv` | Counts and support rates by reader and for the final decisions. |

In `final_labels.csv`, `agreed` indicates that the two initial labels matched. For disputed scopes, `adjudicated` indicates a majority after the third vote. When all three votes differ, `status` is `split`, `final_label` is empty and `analysis_label` is `uncertain`. Use `analysis_label` to reproduce the summary counts.

The rows marked `Final` in `summary.csv` report support among determinate judgments in `precision_excl_uncertain_pct`. The Water results are 102/233 (43.8%) for local context, 87/231 (37.7%) for the main text and 111/232 (47.8%) for the entire chapter. [Notebook 15](../region/causal-extraction/notebooks/15_water_final_evaluation.ipynb) also breaks these results down by extraction site.

## Individual exports

For the original per-reader JSON or CSV format, supply the files explicitly. For example, with the six Water submissions in a separate directory, run:

~~~sh
python 02_causal-extraction/annotation_tool/aggregate.py "results/*_submit.json" --method all --out private_results
~~~

The merged output retains identifying fields and evidence quotations when present in the input. The public data use reader codes and location identifiers.
