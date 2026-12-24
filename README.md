# CardioTime — Exploratory Cardiac Event Time-Series Modeling

A historical research-oriented machine learning project exploring time-series and baseline features using TensorFlow/Keras models.

**Educational research only. Not a clinically validated medical device or diagnostic tool. Do not use model outputs for patient care or emergency decisions.**

## Repository guide

| Path | Purpose |
| --- | --- |
| [solver.py](solver.py) | Model design, preprocessing and training experiments |
| [constants.py](constants.py) | Data-column and project constants |
| [utils.py](utils.py) | Evaluation and plotting helpers |
| [test_input_sota.py](test_input_sota.py) | Existing model-loading/test-input example |
| [requirements.txt](requirements.txt) | Historical dependency pins |
| `*.h5`, `*.pb`, `variables/` | Existing serialized model artifacts |
| `*.csv`, `Data 2.xlsx` | Existing data files; source, permissions and privacy require review |

The solver imports LSTM and bidirectional layers, data imputation and SMOTE-related processing. This describes the existing code only; no claim is made about clinical effectiveness or comparative performance.

## Research review priorities

- Verify data provenance, participant consent, permitted use and de-identification before processing or distributing data.
- Audit model design, temporal split methodology, leakage, class imbalance and evaluation.
- Use a clean environment with reviewed dependency versions. Treat serialized model files as untrusted until verified.
- Independently validate any scientific claims; clinical use requires an appropriate validation and governance process.

**Status:** Historical experimental code. Dataset provenance, performance metrics, model behavior and deployment have not been independently validated.
