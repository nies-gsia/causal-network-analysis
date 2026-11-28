# Causal relation extraction

This module extracts reported causal relationships from the IPCC AR6 WGII report using ClimateBERT and a conditional random field (CRF).

The extraction consists of two main stages: causal sentence classification and cause-and-effect span detection. The extracted relationships are then processed to construct causal networks.

## Directory structure

- `region/`: Causal relation extraction for seven regions (Chapters 9–15).
- `sector/`: Causal relation extraction for seven sectors (Chapters 2–8).

## Input data

Download the corresponding chapters of the IPCC AR6 WGII report from the official IPCC website.

See the following README files for the download links, required filenames, and locations of the input files:

- [Regional chapters](region/causal-extraction/data/input/README.md)
- [Sectoral chapters](sector/causal-extraction/data/input/README.md)

## Usage

The regional and sectoral analyses are performed separately.

Run the notebooks in the corresponding directories:

- `region/causal-extraction/notebooks/`
- `sector/causal-extraction/notebooks/`

An OpenAI API key is required for the LLM-based processing.

## Output

The resulting regional and sectoral node and edge lists are used in `03_integration`.