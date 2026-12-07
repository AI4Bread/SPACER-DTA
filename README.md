# SPACER-DTA

Spectral Pocket-Aware Cross-modal Encoder Representation for Drug--Target Affinity Prediction

## Data

Prepare the following files under `data/<dataset>/`:

```text
data/davis/
├── ligands_can.txt
├── proteins.txt
├── Y
├── aln/<target_id>.aln
├── pconsc4/<target_id>.npy
└── pocket/<target_id>.json
```


## Usage

Run from this directory:

```bash
# Check data
python main.py --dataset davis --check-data

# Train
python main.py --dataset davis --split_mode standard --seed 42 --gpu 0

# Evaluate
python main.py --dataset davis --split_mode standard --seed 42 \
  --checkpoint SPEACER_output/SPEACER_davis_standard_seed42/best_model.pth
```

