# VACE supplementary code

VACE is a visually guided audiovisual cue enhancement framework for
utterance-level emotion recognition on IEMOCAP and MELD.

## Main modules

| Dataset | Training module | Evaluation module |
| --- | --- | --- |
| IEMOCAP | VACE_IEMOCAP.train_VACE_IEMOCAP | VACE_IEMOCAP.test_VACE_IEMOCAP |
| MELD | VACE_MELD.train_VACE_MELD | VACE_MELD.test_VACE_MELD |

The common package implements feature injection, modality control, and visual
contrastive decoding. Run the modules with python -m from the extracted VACE
directory.

## Setup

Install a CUDA-compatible PyTorch build and the packages in requirements.txt.
Obtain IEMOCAP and MELD from their dataset providers. Prepare the utterance
tables, facial and prosodic descriptions, and aligned audio and visual
embeddings. The dataset modules define input paths and their environment
variable overrides. Training requires the backbone model, and evaluation
requires the corresponding trained LoRA adapter and router weights.

## Tests

From the project root, run:

    python -m unittest discover -s tests -v

The tests cover backbone handling, evaluation sharding, and label-level and
token-level visual contrastive decoding.

## Paper settings and three-seed evaluation

Run from the project root. Set the dataset's train/test input paths as
described above. For validation also set the dataset-prefixed environment
variables DEV_FACE_JSON, DEV_AUDIO_JSON, DEV_RAW_AUDIO_EMB_PATH and
DEV_FACE_EMB_PATH. MELD additionally requires MELD_DEV_CSV. IEMOCAP uses
IEMOCAP_TIMELINE_CSV for Sessions 01–05 and selects Session 04 for
validation and Session 05 for test.

    python run_VACE.py iemocap --output outputs/paper_iemocap
    python run_VACE.py meld --output outputs/paper_meld

Each command trains the full VACE on seeds 42, 123 and 2026, selects one
coefficient per dataset by mean validation W-F1 over the three seeds from
{0.1, 0.3, 0.5} (ties prefer the smaller coefficient), and fixes it before
test inference. This is a dataset-level validation calibration convention
because the paper does not give a unique rule for adapting a shared alpha.
Test evaluation uses full-label mean log-likelihood including EOS and
beta=0.1. Results are fractions in results.json and sample standard
deviations use n-1. The prompt-template default is three preceding
utterances. Set IEMOCAP_CONTEXT_TURNS or MELD_CONTEXT_TURNS before launching
to test another history size. Run each command on a single visible GPU
to keep the effective training batch size at 16.
