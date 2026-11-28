# Network clustering

This module compares and clusters the integrated causal networks across seven regions and seven sectors.

Network distances are calculated based on structural and semantic similarities. Structural similarity is assessed using NetLSD, and semantic similarity is assessed using node embeddings. Hierarchical clustering is performed using a combination of these distances.

## Directory structure

- `notebooks/`: Jupyter notebooks for network clustering.
- `src/`: Python scripts and configuration files.
- `outputs/`: Distance matrices and clustering results.

## Input data

The integrated regional and sectoral networks constructed in `03_integration` are used as input.

## Usage

Run the notebook in `notebooks/`.

The parameters for distance calculation and clustering are specified in `src/config.py`.

## Output

The outputs include structural, semantic, and combined distance matrices, as well as clustering results for the regional and sectoral networks.