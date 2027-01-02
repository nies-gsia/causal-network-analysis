# Causal network analysis of loss and damage and adaptation

This repository contains the code used in the following study:

"Constructing causal networks of loss and damage and adaptation from reported causal relationships using deep learning and expert knowledge"

## Overview

This study constructs causal networks of climate change-related loss and damage (L&D) and adaptation using text mining, deep learning, and expert knowledge. The constructed networks are compared across seven regions and seven sectors.

## Repository structure

- [01_skeleton-construction](01_skeleton-construction/README.md): Construction of a co-occurrence network and a causal network based on expert annotations.
- [02_causal-extraction](02_causal-extraction/README.md): Construction of regional and sectoral causal networks using deep learning-based causal relation extraction.
- [03_integration](03_integration/README.md): Integration of the extracted causal networks with the expert-defined skeleton.
- [04_network-clustering](04_network-clustering/README.md): Comparison and clustering of the integrated causal networks.
- `99_bonus/`: Additional scripts and analyses.

## Input data

The original PDF files used in this study are not distributed with this repository. Please download them from the official websites of the respective publishers.

The download links, required filenames, and locations of the input files are provided in the following README files:

- [Skeleton construction (8 reports)](01_skeleton-construction/data/pdfs_raw/README.md)
- [Causal relation extraction by region (7 IPCC chapters)](02_causal-extraction/region/causal-extraction/data/input/README.md)
- [Causal relation extraction by sector (7 IPCC chapters)](02_causal-extraction/sector/causal-extraction/data/input/README.md)

The source documents are subject to the copyright and licensing terms of their respective publishers.

## Usage

The main analysis consists of four steps:

1. Skeleton construction
2. Causal relation extraction
3. Network integration
4. Network clustering

Please refer to the README files and notebooks in each directory for the details of the analysis.

Some parts of the code require an OpenAI API key. Users need to prepare their own API key to run these parts.

## Data availability

The datasets generated during this study are available at:

[https://doi.org/10.6084/m9.figshare.31471966](https://doi.org/10.6084/m9.figshare.31471966)

## Code availability

An archived version of this repository is available on Zenodo:

[https://doi.org/10.5281/zenodo.25871458](https://doi.org/10.5281/zenodo.25871458)

## License

The code in this repository is licensed under the BSD 3-Clause License.
See the [LICENSE](LICENSE) file for details.
