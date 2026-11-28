# Network integration

This module integrates the regional and sectoral causal networks constructed in `02_causal-extraction` with the expert-defined skeleton constructed in `01_skeleton-construction`.

The integration is based on semantic similarity between node expressions, edge direction adjustment, and graph traversal.

## Directory structure

- `data/`: Node and edge lists used as input.
- `notebooks/`: Jupyter notebooks for network integration and analysis.
- `src/`: Python scripts and configuration files.
- `output/`: Integrated networks and analysis results.

## Input data

The following networks are used as input:

- Regional and sectoral causal networks (network A).
- Expert-defined skeleton (network B).

## Usage

Run the network integration notebook in `notebooks/`.

The other notebooks are used for visualization and further analysis of the integrated networks.

An OpenAI API key is required to generate text embeddings.

## Output

The integrated networks (network C) are saved as node and edge lists in `output/`.

These networks are used in `04_network-clustering`.