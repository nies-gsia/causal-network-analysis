# Human assessment of the Water network

[Notebook 15](../../../../notebooks/15_water_final_evaluation.ipynb) reproduces the assessment of the literature-derived network for [IPCC AR6 WGII, Chapter 4](https://www.ipcc.ch/report/ar6/wg2/chapter/chapter-4/). It covers all 234 directed edges retained after post-processing and before integration with the expert skeleton.

Open the notebook in Jupyter and run the cells in order. The analysis uses pandas and reads the two CSV files in this directory. The saved results were calculated with Python 3.12 and pandas 3.1.2. The notebook runs offline.

## Edges

Each row of `edges.csv` identifies a directed edge from `cause` to `effect`. The endpoint strings retain the spellings and punctuation of the network data. The annotation tool assigned the `edge_id` values. The `evaluation_edge_id` column links the same ordered pair to the [chapter-level analysis](../chapter_level_precision/source_chapter_edge_comparison.csv) in Notebook 11.

`source_location` identifies the representative extraction site. For example, `p5_s27` is sentence 27 on page 5 in the processed chapter. `source_section` records whether that site was in the main text (204 edges) or the reference list (30 edges).

## Judgments

The annotation tool (version 0.12.1, criteria 2026-12-21b) recorded 529 judgments. In `judgments.csv`, `edge_id` links to the edge list and `rater` identifies a reader within this dataset.

- `primary`: two of five readers (R1–R5) assessed each edge independently, giving 468 judgments.
- `adjudication`: a sixth reader (A) assessed the 61 edges with a disagreement in at least one scope. This reader had previously assessed W133, W137 and W199. Only the judgments from the adjudication round enter the vote for these three edges.

The `label` column records the judgment for the entire chapter. Readers chose `supported` when the evidence supported both endpoints and the direction of the relationship, `not_supported` when the evidence was insufficient, or `uncertain` when they could not decide.

For supported judgments, `evidence` lists the locations recorded by the reader, separated by a vertical bar. Each entry gives the location, the section (`main_text` or `references`) and, where applicable, the tag `local`. For example, `p5_s26:main_text:local` identifies a passage in the main text within the local window. The window includes the source sentence and one neighboring sentence on either side, skipping short segments and stopping at the reference list boundary. The location tags preserve the annotation tool's classification without distributing the chapter text.

## Results

The notebook calculates agreement from the initial judgments. It applies the majority rule separately to each disputed scope and counts a three-way split as uncertain. Support rates exclude uncertain judgments. The reported bounds show how the rates change if all uncertain judgments are counted as unsupported or supported.

The `results` data frame contains the final labels by edge, and `decisions` records how each label was determined. The other tables are `summary`, `agreement`, `pairwise`, `by_source` and `changes`. To save the edge-level results after running the notebook, use `results.to_csv("water_edge_labels.csv")`.
