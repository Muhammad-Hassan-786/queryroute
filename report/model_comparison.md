# Model Comparison

| model | split | params | accuracy | macro_f1 | weighted_f1 | macro_precision | macro_recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all-MiniLM-L6-v2 + LogisticRegression | test | C=20.0, cw=None | 0.9162 | 0.9162 | 0.9162 | 0.9196 | 0.9162 |
| TF-IDF (1-2g) + LinearSVM | test | Best Val TF-IDF Baseline | 0.8864 | 0.8865 | 0.8865 | 0.8899 | 0.8864 |
| all-MiniLM-L6-v2 + LinearSVM | val | C=2.0, cw=balanced | 0.9273 | 0.9285 | 0.9275 | 0.931 | 0.9293 |
| all-MiniLM-L6-v2 + LogisticRegression | val | C=20.0, cw=None | 0.9213 | 0.9235 | 0.9215 | 0.9292 | 0.922 |
| TF-IDF (1-2g) + LinearSVM | val | C=1.0, cw=None, min_df=1, max_feat=None | 0.892 | 0.8935 | 0.8919 | 0.8998 | 0.8937 |
| TF-IDF (1-2g) + LinearSVM (Calibrated) | val | C=1.0, cw=None, cv=3 sigmoid | 0.888 | 0.8896 | 0.888 | 0.8955 | 0.8903 |
| TF-IDF (1-2g) + LogisticRegression | val | C=10.0, cw=None, min_df=1, max_feat=None | 0.884 | 0.8838 | 0.8843 | 0.8928 | 0.884 |
