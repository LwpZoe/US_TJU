# Source audit

- The 40 published `code0906B` files were compared byte for byte with the corresponding files on the Backbone training server (`code0906B`, port 53062). All 40 match. This includes `summarize_five_folds.py`, whose SHA-256 is `e808403dc38ccf556721b252ccb1ef2a890cfb2506b506b95d48a2509003187b` in both locations.
- The 41 published `code_c` files and 41 published `code_e` files were compared byte for byte with the local frozen test source copies. All 82 match.
- The frozen evaluation manifest identifies the tested final weight SHA-256 values as B3 `6345d77e25726abba7720378b8b6dfe21104abba88a56d09914bf7060742e559`, C2 `fea27bb56f5212a348ecfd8dc82140ae31dde1ed885bc8bed4e59ca5b5ce9e87`, and E3 ReLU `2bacf84df89667c0612e7d373528707f69f43b35668c872abfc6a4ebc36e656f`. These weights are not stored in Git.
- The B3 final trainval weight on the Backbone server is `outputs/b3_swin_t_fpn_v3_cv_seed2027_trainval_refit/final_model_epoch59.pth` under `code0906B`. Its SHA-256 matches the frozen evaluation manifest.

The audit covers the published source files and frozen evaluator identity. It does not include data, weights, generated outputs, or superseded experiment files.
