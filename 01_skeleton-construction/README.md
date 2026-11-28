# Skeleton construction

This module constructs a co-occurrence network of climate- and environment-related terms from eight reports published by international organizations. The co-occurrence network is then converted into a directed causal network (skeleton) through expert annotations.

## Directory structure

- `data/`: Input data and intermediate data.
- `notebooks/`: Jupyter notebooks for network construction.
- `src/`: Python scripts used in the notebooks.
- `outputs/`: Output files.
- `requirements.txt`: Required Python packages.

## Input data

Download the eight reports and place them in `data/pdfs_raw/`.

See [data/pdfs_raw/README.md](data/pdfs_raw/README.md) for the download links and required filenames.

## Usage

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Run the notebooks in `notebooks/` in numerical order.

An OpenAI API key is required for the LLM-based processing.

## Output

The resulting node and edge lists of the skeleton are used in `03_integration`.