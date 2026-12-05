# ml/

Research code for training and evaluating models. **Nothing here is implemented yet.**
Each sub-folder maps to a stage in `ML_IMPLEMENTATION_GUIDE.md`. Trained weights go in
`checkpoints/<model_name>/` together with a `manifest.json` (format documented in
`backend/app/inference/real.py`). Datasets go in `data/` and are git-ignored.
