import os
from pathlib import Path
from VACE_MELD.project_paths import (
    ADAPTERS_ROOT,
    AUDIO_EMBEDDINGS_ROOT,
    BASE_MODEL_ID,
    ERROR_ANALYSIS_ROOT,
    HF_CACHE,
    LEGACY_NEWWORK_ROOT,
    PROJECT_ROOT,
    ensure_output_dirs,
    variant_name,
)
from common.backbones import evidence_marker_ids, base_model, is_legacy_qwen, training_text, configure_tokenizer, mask_native_labels, require_runtime, save_backbone_manifest
from common.backbone_embeddings import tag_embeddings
from common.modality_control import router_inputs, injection_kwargs, checkpoint_modalities
from common.raw_audio import (
    AudioPrefixProjector,
    AudioResidualFusionHead,
    DescriptionConditionedAudioResidualProjector,
    FaceValidatedAudioLateFusionHead,
    FaceValidatedDescriptionConditionedAudioResidualProjector,
    VisionAnchoredEvidenceRouter,
    add_evidence_to_spans,
    add_residual_to_spans,
    find_bounded_content_spans,
    find_optional_bounded_content_spans,
    load_audio_embedding_table,
    parse_bool_env,
    prepend_audio_prefix,
    supervised_contrastive_loss,
)

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("trl").setLevel(logging.ERROR)

import transformers
transformers.logging.set_verbosity_error()
import json

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed
)
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer
from common.model_loading import load_causal_lm, resolve_training_device_map
from common.distributed_training import connect_auxiliary_parameters
from VACE_MELD.prompt_ablation_common import (
    BASELINE_CONFIG,
    build_context,
    build_instruction,
)

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def unwrap_parallel_model(model):
    while hasattr(model, "module"):
        model = model.module
    return model


MODEL_ID = base_model("meld")
CLIP_ALIGN_ENV = "NEWWORK_ENABLE_CLIP_ALIGN"
RAW_AUDIO_ENV = "NEWWORK_ENABLE_RAW_AUDIO"
RAW_AUDIO_RESIDUAL_ENV = "MELD_RAW_AUDIO_RESIDUAL_FUSION"
RAW_AUDIO_PROMPT_RESIDUAL_ENV = "MELD_RAW_AUDIO_PROMPT_RESIDUAL"
FACE_VALIDATED_PROMPT_RESIDUAL_ENV = "MELD_FACE_VALIDATED_PROMPT_RESIDUAL"
FACE_AUDIO_LATE_FUSION_ENV = "MELD_FACE_AUDIO_LATE_FUSION"
CONTEXT_TURNS = int(os.environ.get("MELD_CONTEXT_TURNS", "3"))


def default_output_dir() -> str:
    base_name = "qwen_meld_emotion_lora_facs_align20_audio_fixed"
    if parse_bool_env(os.environ.get(RAW_AUDIO_ENV), default=False):
        base_name += f"_raw_audio_ctx{CONTEXT_TURNS}"
        if parse_bool_env(
            os.environ.get(RAW_AUDIO_PROMPT_RESIDUAL_ENV),
            default=False,
        ):
            base_name += "_prompt_residual"
            if parse_bool_env(
                os.environ.get(FACE_VALIDATED_PROMPT_RESIDUAL_ENV),
                default=False,
            ):
                base_name += "_face_validated"
        elif parse_bool_env(
            os.environ.get(FACE_AUDIO_LATE_FUSION_ENV),
            default=False,
        ):
            base_name += "_face_audio_late_fusion"
        elif parse_bool_env(os.environ.get(RAW_AUDIO_RESIDUAL_ENV), default=False):
            base_name += "_residual"
        if parse_bool_env(os.environ.get("MELD_RAW_AUDIO_USE_GATE"), default=False):
            base_name += "_gated"
        if os.environ.get("MELD_WARM_START_ADAPTER"):
            base_name += "_warm_audio_only"
    elif CONTEXT_TURNS != 1:
        base_name += f"_ctx{CONTEXT_TURNS}"
    return str(ADAPTERS_ROOT / variant_name(base_name))


OUTPUT_DIR = os.environ.get("MELD_OUTPUT_DIR", default_output_dir())

TRAIN_CSV = os.environ.get(
    "MELD_TRAIN_CSV",
    str(PROJECT_ROOT / "assets" / "meld" / "train_sent_emo.csv"),
)
TRAIN_FACE_JSON = os.environ.get(
    "MELD_TRAIN_FACE_JSON",
    str(LEGACY_NEWWORK_ROOT / "physical_description_train5_3.json"),
)
GENERATED_TRAIN_AUDIO_JSON = (
    PROJECT_ROOT / "assets" / "meld" / "train_audio_data_generated.json"
)
TRAIN_AUDIO_JSON = os.environ.get(
    "MELD_TRAIN_AUDIO_JSON",
    str(
        GENERATED_TRAIN_AUDIO_JSON
        if (
            GENERATED_TRAIN_AUDIO_JSON.exists()
            or parse_bool_env(
                os.environ.get(RAW_AUDIO_PROMPT_RESIDUAL_ENV),
                default=False,
            )
        )
        else LEGACY_NEWWORK_ROOT / "meld_train_audio_nlp_features_v2.json"
    ),
)
DEV_CSV = os.environ.get(
    "MELD_DEV_CSV",
    str(PROJECT_ROOT / "assets" / "meld" / "dev_sent_emo.csv"),
)
DEV_FACE_JSON = os.environ.get(
    "MELD_DEV_FACE_JSON",
    str(LEGACY_NEWWORK_ROOT / "physical_description_dev5_3.json"),
)
GENERATED_DEV_AUDIO_JSON = (
    PROJECT_ROOT / "assets" / "meld" / "dev_audio_data_generated.json"
)
DEV_AUDIO_JSON = os.environ.get(
    "MELD_DEV_AUDIO_JSON",
    str(
        GENERATED_DEV_AUDIO_JSON
        if (
            GENERATED_DEV_AUDIO_JSON.exists()
            or parse_bool_env(
                os.environ.get(RAW_AUDIO_PROMPT_RESIDUAL_ENV),
                default=False,
            )
        )
        else ERROR_ANALYSIS_ROOT
        / "meld_dev_audio_nlp_features_v2_compatible.json"
    ),
)
CLIP_EMB_PATH = os.environ.get(
    "MELD_CLIP_EMB_PATH",
    str(PROJECT_ROOT / "face_clip_embeddings.pt")
    if (PROJECT_ROOT / "face_clip_embeddings.pt").exists()
    else str(LEGACY_NEWWORK_ROOT / "face_clip_embeddings.pt"),
)

BATCH_SIZE = int(os.environ.get("MELD_TRAIN_BATCH_SIZE", "1"))
GRAD_ACC_STEPS = int(os.environ.get("MELD_GRAD_ACC_STEPS", "16"))
EPOCHS = float(os.environ.get("MELD_TRAIN_EPOCHS", "1"))
LR = float(os.environ.get("MELD_LEARNING_RATE", "2e-4"))
RAW_AUDIO_TOKENS = int(os.environ.get("MELD_RAW_AUDIO_TOKENS", "4"))
RAW_AUDIO_BOTTLENECK_DIM = int(os.environ.get("MELD_RAW_AUDIO_BOTTLENECK_DIM", "512"))
RAW_AUDIO_USE_GATE = parse_bool_env(os.environ.get("MELD_RAW_AUDIO_USE_GATE"), default=False)
RAW_AUDIO_GATE_INIT = float(os.environ.get("MELD_RAW_AUDIO_GATE_INIT", "0.05"))
RAW_AUDIO_AUX_WEIGHT = float(os.environ.get("MELD_RAW_AUDIO_AUX_WEIGHT", "0.0"))
RAW_AUDIO_SCL_WEIGHT = float(os.environ.get("MELD_RAW_AUDIO_SCL_WEIGHT", "0.0"))
RAW_AUDIO_SCL_TEMP = float(os.environ.get("MELD_RAW_AUDIO_SCL_TEMP", "0.07"))
RAW_AUDIO_MODULES_NAME = "raw_audio_modules.pt"
WARM_START_ADAPTER = os.environ.get("MELD_WARM_START_ADAPTER", "").strip()
FREEZE_WARM_START_LORA = parse_bool_env(
    os.environ.get("MELD_FREEZE_WARM_START_LORA"),
    default=True,
)
TRAIN_AUDIO_ONLY = parse_bool_env(
    os.environ.get("MELD_TRAIN_AUDIO_ONLY"),
    default=bool(WARM_START_ADAPTER),
)
RESIDUAL_FUSION_ENABLED = parse_bool_env(
    os.environ.get(RAW_AUDIO_RESIDUAL_ENV),
    default=False,
)
PROMPT_RESIDUAL_ENABLED = parse_bool_env(
    os.environ.get(RAW_AUDIO_PROMPT_RESIDUAL_ENV),
    default=False,
)
PROMPT_RESIDUAL_COVERAGE_WEIGHT = float(
    os.environ.get("MELD_RAW_AUDIO_COVERAGE_LOSS_WEIGHT", "0.10")
)
PROMPT_RESIDUAL_DELTA_WEIGHT = float(
    os.environ.get("MELD_RAW_AUDIO_DELTA_LOSS_WEIGHT", "0.001")
)
PROMPT_RESIDUAL_BOTTLENECK_DIM = int(
    os.environ.get("MELD_RAW_AUDIO_PROMPT_BOTTLENECK_DIM", "256")
)
PROMPT_RESIDUAL_GATE_INIT = float(
    os.environ.get("MELD_RAW_AUDIO_PROMPT_GATE_INIT", "0.02")
)
FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED = parse_bool_env(
    os.environ.get(FACE_VALIDATED_PROMPT_RESIDUAL_ENV),
    default=False,
)
FACE_AUDIO_LATE_FUSION_ENABLED = parse_bool_env(
    os.environ.get(FACE_AUDIO_LATE_FUSION_ENV),
    default=False,
)
FACE_AUDIO_LATE_BOTTLENECK_DIM = int(
    os.environ.get("MELD_FACE_AUDIO_LATE_BOTTLENECK_DIM", "256")
)
FACE_AUDIO_LATE_GATE_HIDDEN_DIM = int(
    os.environ.get("MELD_FACE_AUDIO_LATE_GATE_HIDDEN_DIM", "64")
)
FACE_AUDIO_LATE_GATE_INIT = float(
    os.environ.get("MELD_FACE_AUDIO_LATE_GATE_INIT", "0.05")
)
FACE_AUDIO_LATE_FUSION_SCALE = float(
    os.environ.get("MELD_FACE_AUDIO_LATE_FUSION_SCALE", "1.0")
)
FACE_AUDIO_LATE_AUDIO_WEIGHT = float(
    os.environ.get("MELD_FACE_AUDIO_LATE_AUDIO_WEIGHT", "0.10")
)
FACE_AUDIO_LATE_FACE_WEIGHT = float(
    os.environ.get("MELD_FACE_AUDIO_LATE_FACE_WEIGHT", "0.05")
)
FACE_AUDIO_LATE_GATE_WEIGHT = float(
    os.environ.get("MELD_FACE_AUDIO_LATE_GATE_WEIGHT", "0.10")
)
FACE_AUDIO_LATE_DELTA_WEIGHT = float(
    os.environ.get("MELD_FACE_AUDIO_LATE_DELTA_WEIGHT", "0.001")
)
FACE_AUDIO_LATE_WARMUP_RATIO = float(
    os.environ.get("MELD_FACE_AUDIO_LATE_WARMUP_RATIO", "0.20")
)
FACE_VALIDATION_GATE_INIT = float(
    os.environ.get("MELD_FACE_VALIDATION_GATE_INIT", "0.02")
)
FACE_VALIDATION_MISSING_GATE = float(
    os.environ.get("MELD_FACE_VALIDATION_MISSING_GATE", "0.0")
)
FACE_VALIDATION_SPARSITY_WEIGHT = float(
    os.environ.get("MELD_FACE_VALIDATION_SPARSITY_WEIGHT", "0.01")
)
PROMPT_RESIDUAL_MIN_FACE_COVERAGE = float(
    os.environ.get("MELD_PROMPT_RESIDUAL_MIN_FACE_COVERAGE", "0.90")
)
PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE = float(
    os.environ.get("MELD_PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE", "0.90")
)
PROMPT_RESIDUAL_ALLOW_MISSING_FACE_CUES = parse_bool_env(
    os.environ.get("MELD_PROMPT_RESIDUAL_ALLOW_MISSING_FACE_CUES"),
    default=False,
)
RESIDUAL_FUSION_ALPHA = float(os.environ.get("MELD_RAW_AUDIO_RESIDUAL_ALPHA", "0.35"))
RESIDUAL_FUSION_LOSS_WEIGHT = float(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_LOSS_WEIGHT", "1.0")
)
RESIDUAL_FUSION_BOTTLENECK_DIM = int(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_BOTTLENECK_DIM", "256")
)
RESIDUAL_CLASS_BALANCED = parse_bool_env(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_CLASS_BALANCED"),
    default=True,
)
RESIDUAL_CLASS_WEIGHT_POWER = float(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_CLASS_WEIGHT_POWER", "0.5")
)
RESIDUAL_CLASS_WEIGHT_MAX = float(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_CLASS_WEIGHT_MAX", "4.0")
)

EMOTIONS = ['neutral', 'surprise', 'fear', 'sadness', 'joy', 'disgust', 'anger']
EMOTION_TO_ID = {emotion: idx for idx, emotion in enumerate(EMOTIONS)}

DEFAULT_TRAIN_AUDIO_EMB_PATH = (
    AUDIO_EMBEDDINGS_ROOT / "meld_train_microsoft_wavlm_base_plus_late4.pt"
)
DEFAULT_DEV_AUDIO_EMB_PATH = (
    AUDIO_EMBEDDINGS_ROOT / "meld_dev_microsoft_wavlm_base_plus_late4.pt"
)
TRAIN_RAW_AUDIO_EMB_PATH = os.environ.get(
    "MELD_TRAIN_RAW_AUDIO_EMB_PATH",
    str(DEFAULT_TRAIN_AUDIO_EMB_PATH),
)
DEV_RAW_AUDIO_EMB_PATH = os.environ.get(
    "MELD_DEV_RAW_AUDIO_EMB_PATH",
    str(DEFAULT_DEV_AUDIO_EMB_PATH),
)
FACE_EMBEDDINGS_ROOT = PROJECT_ROOT / "artifacts" / "face_embeddings"
DEFAULT_TRAIN_FACE_EMB_PATH = FACE_EMBEDDINGS_ROOT / "meld_train_visual_342.pt"
DEFAULT_DEV_FACE_EMB_PATH = FACE_EMBEDDINGS_ROOT / "meld_dev_visual_342.pt"
TRAIN_FACE_EMB_PATH = os.environ.get(
    "MELD_TRAIN_FACE_EMB_PATH",
    str(DEFAULT_TRAIN_FACE_EMB_PATH),
)
DEV_FACE_EMB_PATH = os.environ.get(
    "MELD_DEV_FACE_EMB_PATH",
    str(DEFAULT_DEV_FACE_EMB_PATH),
)
FACE_VALIDATION_MIN_EMB_COVERAGE = float(
    os.environ.get("MELD_FACE_VALIDATION_MIN_EMB_COVERAGE", "0.60")
)


def clip_alignment_enabled() -> bool:
    value = os.environ.get(CLIP_ALIGN_ENV, "0").strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"{CLIP_ALIGN_ENV} must be 1/0, true/false, yes/no, or on/off")


def raw_audio_enabled() -> bool:
    return parse_bool_env(os.environ.get(RAW_AUDIO_ENV), default=False)


def use_bf16_training() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def normalize_trainable_parameter_dtype(model, dtype=torch.float32):
    for param in model.parameters():
        if param.requires_grad and param.dtype != dtype:
            param.data = param.data.to(dtype)


def freeze_model_parameters(model):
    for param in model.parameters():
        param.requires_grad = False


def count_trainable_parameters(model) -> tuple[int, int]:
    trainable = 0
    total = 0
    for param in model.parameters():
        numel = param.numel()
        total += numel
        if param.requires_grad:
            trainable += numel
    return trainable, total

def load_normalized_face_json(json_path):
    from common.Visual_cue import facial_description_available
    if not os.path.exists(json_path):
        return {}
    with open(json_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    normalized_dict = {}
    for k, v in raw_data.items():
        clean_key = os.path.basename(k).split('.')[0]
        if isinstance(v, dict):
            desc = v.get("description", "") or v.get("text", "") or str(v)
        else:
            desc = str(v)
        if facial_description_available(desc):
            normalized_dict[clean_key] = desc
    return normalized_dict


def build_instruction_dataset(
    csv_path,
    face_json_path,
    audio_json_path,
    clip_emb_path=None,
    raw_audio_embeddings=None,
    raw_audio_dim=None,
    face_embeddings=None,
    face_dim=None,
    require_visual_cues=True,
    require_audio_cues=True,
    min_face_coverage=0.0,
    min_audio_coverage=0.0,
):
    if require_visual_cues and not os.path.exists(face_json_path):
        raise FileNotFoundError(f"MELD face cue file not found: {face_json_path}")
    if require_audio_cues and not os.path.exists(audio_json_path):
        if PROMPT_RESIDUAL_ENABLED:
            raise FileNotFoundError(
                f"MELD audio cue file not found: {audio_json_path}. "
                "Generate it first with: python -m "
                "VACE_MELD.precompute_meld_prosody_descriptions "
                "--split train (or --split dev)."
            )
        raise FileNotFoundError(f"MELD audio cue file not found: {audio_json_path}")

    df = pd.read_csv(csv_path)
    face_descs = load_normalized_face_json(face_json_path)
    audio_descs = {}
    if os.path.exists(audio_json_path):
        with open(audio_json_path, 'r', encoding='utf-8') as f:
            audio_descs = json.load(f)
    clip_embeddings = {}
    if clip_emb_path and os.path.exists(clip_emb_path):
        clip_embeddings = torch.load(clip_emb_path, weights_only=True)

    utterances = {
        (row["Dialogue_ID"], row["Utterance_ID"]): row["Utterance"]
        for _, row in df.iterrows()
    }
    prompt_config = dict(BASELINE_CONFIG, context_turns=CONTEXT_TURNS)

    dataset_list = []
    visual_cue_count = 0
    audio_cue_count = 0
    for _, row in df.iterrows():
        d_id, u_id = row['Dialogue_ID'], row['Utterance_ID']
        file_id = f"dia{d_id}_utt{u_id}"
        current_text = row['Utterance']
        context_text = build_context(
            d_id,
            u_id,
            utterances,
            audio_descs,
            prompt_config,
        )

        face_desc = face_descs.get(file_id, "Facial information is unavailable.")
        audio_info = audio_descs.get(file_id, {})
        audio_desc = audio_info.get("combined", "Normal speech.") if isinstance(audio_info, dict) else "Normal speech."
        visual_cue_count += int(file_id in face_descs and bool(str(face_desc).strip()))
        audio_cue_count += int(
            file_id in audio_descs
            and bool(str(audio_desc).strip())
            and audio_desc != "Normal speech."
        )
        target_emotion = row['Emotion'].lower()
        emotion_id = EMOTION_TO_ID[target_emotion]

        instruction = build_instruction(
            row.get("Speaker", "Unknown"),
            context_text,
            face_desc,
            audio_desc,
            current_text,
            prompt_config,
        )

        face_emb = None
        if face_dim is not None:
            face_emb = (
                face_embeddings.get(file_id)
                if face_embeddings is not None
                else None
            )
            has_face_evidence = face_emb is not None
        else:
            has_face_evidence = bool(
                file_id in face_descs and str(face_desc).strip()
            )
        is_real_face = file_id in face_descs
        if is_real_face:
            clip_emb = clip_embeddings.get(file_id, torch.zeros(512))
        else:
            clip_emb = torch.zeros(512)

        sample = {
            "prompt": instruction,
            "response": target_emotion,
            "clip_emb": clip_emb.tolist(),
            "face_desc": face_desc,
            "audio_desc": audio_desc,
            "has_real_face": is_real_face,
            "has_face_evidence": has_face_evidence,
            "emotion": target_emotion,
            "emotion_id": emotion_id,
        }
        if face_dim is not None:
            if face_emb is None:
                face_emb = torch.zeros(face_dim)
            sample["face_emb"] = face_emb.tolist()
        if raw_audio_dim is not None:
            raw_audio_emb = (
                raw_audio_embeddings.get(file_id)
                if raw_audio_embeddings is not None
                else None
            )
            sample["has_raw_audio"] = raw_audio_emb is not None
            if raw_audio_emb is None:
                raw_audio_emb = torch.zeros(raw_audio_dim)
            sample["raw_audio_emb"] = raw_audio_emb.tolist()
        dataset_list.append(sample)
    sample_count = max(len(dataset_list), 1)
    face_coverage = visual_cue_count / sample_count
    audio_coverage = audio_cue_count / sample_count
    print(
        f"Cue coverage for {Path(csv_path).name}: "
        f"face={face_coverage:.2%}, audio={audio_coverage:.2%}"
    )
    if face_coverage < min_face_coverage:
        raise ValueError(
            f"Face cue coverage {face_coverage:.2%} is below the required "
            f"{min_face_coverage:.2%} for {csv_path}"
        )
    if audio_coverage < min_audio_coverage:
        raise ValueError(
            f"Audio-description coverage {audio_coverage:.2%} is below the "
            f"required {min_audio_coverage:.2%} for {csv_path}"
        )
    return Dataset.from_pandas(pd.DataFrame(dataset_list))


def formatting_prompts_func(example, tokenizer=None):
    def format_one(prompt, response):
        if not is_legacy_qwen(MODEL_ID):
            if tokenizer is None:
                raise ValueError("Native backbone formatting requires its tokenizer")
            return training_text(tokenizer, prompt, response)
        return (
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n{response}<|im_end|>"
        )

    if isinstance(example["prompt"], str):
        return format_one(example["prompt"], example["response"])

    output_texts = []
    for i in range(len(example['prompt'])):
        text = format_one(example["prompt"][i], example["response"][i])
        output_texts.append(text)
    return output_texts


def prepare_sft_dataset(dataset, tokenizer=None):
    remove_columns = [
        name for name in ("prompt", "response") if name in dataset.column_names
    ]
    prepared = dataset.map(
        lambda example: {"text": formatting_prompts_func(example, tokenizer)},
        remove_columns=remove_columns,
    )
    if tokenizer is not None and not is_legacy_qwen(MODEL_ID):
        prepared = prepared.map(lambda row: tokenizer(row["text"], add_special_tokens=False), desc="Native chat tokenization")
    return prepared


class FACSToCLIPProjector(nn.Module):
    def __init__(self, hidden_size, clip_dim=512):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, clip_dim),
        )

    def forward(self, x):
        return self.proj(x)

class CollatorWithCLIP:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, examples):
        input_ids = [e["input_ids"].tolist() if isinstance(e["input_ids"], torch.Tensor)
                     else list(e["input_ids"]) for e in examples]

        padded = self.tokenizer.pad(
            {"input_ids": input_ids},
            padding=True,
            return_tensors="pt",
        )
        labels = padded["input_ids"].clone()
        assistant_marker = self.tokenizer.encode(
            "<|im_start|>assistant", add_special_tokens=False
        )
        nl_id = self.tokenizer.encode("\n", add_special_tokens=False)[0]

        for i in range(len(input_ids)):
            seq = padded["input_ids"][i].tolist()
            found = False
            for pos in range(len(seq) - len(assistant_marker)):
                if seq[pos:pos + len(assistant_marker)] == assistant_marker:
                    for j in range(pos + len(assistant_marker), len(seq)):
                        if seq[j] == nl_id:
                            labels[i, :j + 1] = -100
                            found = True
                            break
                    break
            if not found:
                labels[i, :] = -100

        if not is_legacy_qwen(MODEL_ID):
            labels = mask_native_labels(self.tokenizer, padded["input_ids"], padded["attention_mask"])

        batch = {
            "input_ids": padded["input_ids"],
            "attention_mask": padded["attention_mask"],
            "labels": labels,
        }
        if "clip_emb" in examples[0]:
            clip_vals = []
            for e in examples:
                v = e["clip_emb"]
                if isinstance(v, list):
                    clip_vals.append(torch.tensor(v))
                else:
                    clip_vals.append(v)
            batch["clip_emb"] = torch.stack(clip_vals)
        for key in [
            "face_desc",
            "audio_desc",
            "has_real_face",
            "has_face_evidence",
        ]:
            if key in examples[0]:
                batch[key] = [e[key] for e in examples]
        if "raw_audio_emb" in examples[0]:
            audio_vals = []
            for e in examples:
                v = e["raw_audio_emb"]
                if isinstance(v, list):
                    audio_vals.append(torch.tensor(v, dtype=torch.float32))
                else:
                    audio_vals.append(v.float())
            batch["raw_audio_emb"] = torch.stack(audio_vals)
        if "face_emb" in examples[0]:
            face_vals = []
            for e in examples:
                v = e["face_emb"]
                if isinstance(v, list):
                    face_vals.append(torch.tensor(v, dtype=torch.float32))
                else:
                    face_vals.append(v.float())
            batch["face_emb"] = torch.stack(face_vals)
        if "has_raw_audio" in examples[0]:
            batch["has_raw_audio"] = [bool(e["has_raw_audio"]) for e in examples]
        if "emotion_id" in examples[0]:
            batch["emotion_id"] = torch.tensor(
                [int(e["emotion_id"]) for e in examples],
                dtype=torch.long,
            )

        return batch

class FACSAlignTrainer(SFTTrainer):
    def __init__(
        self,
        *args,
        align_weight=0.05,
        align_temperature=0.07,
        clip_align_enabled=False,
        raw_audio_enabled=False,
        residual_fusion_enabled=False,
        residual_fusion_loss_weight=1.0,
        residual_class_weights=None,
        prompt_residual_enabled=False,
        prompt_residual_coverage_weight=0.1,
        prompt_residual_delta_weight=0.001,
        face_validated_prompt_residual=False,
        face_validation_sparsity_weight=0.01,
        face_audio_late_fusion_enabled=False,
        face_audio_late_fusion_scale=1.0,
        face_audio_late_audio_weight=0.10,
        face_audio_late_face_weight=0.05,
        face_audio_late_gate_weight=0.10,
        face_audio_late_delta_weight=0.001,
        face_audio_late_warmup_ratio=0.20,
        raw_audio_aux_weight=0.0,
        raw_audio_scl_weight=0.0,
        raw_audio_scl_temperature=0.07,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.align_weight = align_weight
        self.align_temperature = align_temperature
        self.clip_align_enabled = clip_align_enabled and align_weight > 0
        self.raw_audio_enabled = raw_audio_enabled
        self.residual_fusion_enabled = residual_fusion_enabled and raw_audio_enabled
        self.prompt_residual_enabled = prompt_residual_enabled and raw_audio_enabled
        self.raw_audio_residual_loss_weight = float(residual_fusion_loss_weight)
        self.residual_class_weights = residual_class_weights
        self.prompt_residual_coverage_weight = float(
            prompt_residual_coverage_weight
        )
        self.prompt_residual_delta_weight = float(
            prompt_residual_delta_weight
        )
        self.face_validated_prompt_residual = (
            bool(face_validated_prompt_residual)
            and self.prompt_residual_enabled
        )
        self.face_validation_sparsity_weight = float(
            face_validation_sparsity_weight
        )
        self.face_audio_late_fusion_enabled = bool(
            face_audio_late_fusion_enabled
        ) and raw_audio_enabled
        self.face_audio_late_fusion_scale = float(
            face_audio_late_fusion_scale
        )
        self.face_audio_late_audio_weight = float(
            face_audio_late_audio_weight
        )
        self.face_audio_late_face_weight = float(
            face_audio_late_face_weight
        )
        self.face_audio_late_gate_weight = float(
            face_audio_late_gate_weight
        )
        self.face_audio_late_delta_weight = float(
            face_audio_late_delta_weight
        )
        self.face_audio_late_warmup_ratio = float(
            face_audio_late_warmup_ratio
        )
        self.raw_audio_aux_weight = raw_audio_aux_weight if raw_audio_enabled else 0.0
        self.raw_audio_scl_weight = raw_audio_scl_weight if raw_audio_enabled else 0.0
        self.raw_audio_scl_temperature = raw_audio_scl_temperature

        if self.clip_align_enabled and not hasattr(self.model, 'projector'):
            raise RuntimeError("model is missing projector; set model.projector after get_peft_model")
        if self.residual_fusion_enabled and not hasattr(self.model, "audio_residual_head"):
            raise RuntimeError("model is missing audio_residual_head")
        if self.prompt_residual_enabled and not hasattr(
            self.model,
            "audio_prompt_residual_projector",
        ):
            raise RuntimeError("model is missing audio_prompt_residual_projector")
        if self.raw_audio_enabled and not self.residual_fusion_enabled and not hasattr(self.model, "audio_projector"):
            if (
                not self.prompt_residual_enabled
                and not self.face_audio_late_fusion_enabled
            ):
                raise RuntimeError("model is missing audio_projector")
        if self.raw_audio_aux_weight > 0 and not hasattr(self.model, "audio_emotion_head"):
            raise RuntimeError("model is missing audio_emotion_head")
        if self.face_audio_late_fusion_enabled and not hasattr(
            self.model,
            "face_audio_late_fusion_head",
        ):
            raise RuntimeError("model is missing face_audio_late_fusion_head")

        self.emo_to_class_id = {}
        for cid, emo in enumerate(EMOTIONS):
            for variant in [emo, " " + emo, emo.capitalize()]:
                tid = self._tokenizer.encode(variant, add_special_tokens=False)[0]
                self.emo_to_class_id[tid] = cid

        self.total_ce_loss = 0.0
        self.total_align_loss = 0.0
        self.total_audio_aux_loss = 0.0
        self.total_audio_scl_loss = 0.0
        self.total_audio_residual_loss = 0.0
        self.total_audio_coverage_loss = 0.0
        self.total_audio_delta_loss = 0.0
        self.total_face_gate_loss = 0.0
        self.total_face_gate_value = 0.0
        self.total_late_fusion_loss = 0.0
        self.total_late_audio_loss = 0.0
        self.total_late_face_loss = 0.0
        self.total_late_gate_loss = 0.0
        self.total_late_gold_gate = 0.0
        self.total_late_negative_gate = 0.0
        self.total_late_help_target = 0.0
        self.cur_step_count = 0

        self.vocal_tone_marker_ids = evidence_marker_ids(self._tokenizer,
            "[Vocal Tone]:",
            add_special_tokens=False,
        )
        self.facial_expression_marker_ids = evidence_marker_ids(self._tokenizer,
            "[Facial Expression]:",
            add_special_tokens=False,
        )
        self.current_dialogue_marker_ids = evidence_marker_ids(self._tokenizer,
            "[Current Dialogue]:",
            add_special_tokens=False,
        )
        self.output_marker_ids = evidence_marker_ids(self._tokenizer,
            "Output exactly one of the following emotions:",
            add_special_tokens=False,
        )
        self.label_first_token_ids = []
        for emotion in EMOTIONS:
            token_ids = self._tokenizer.encode(
                emotion,
                add_special_tokens=False,
            )
            if not token_ids:
                raise ValueError(f"Could not tokenize emotion label: {emotion}")
            self.label_first_token_ids.append(token_ids[0])

    def _build_evidence_spans(self, input_ids: torch.Tensor):
        visual_spans = find_optional_bounded_content_spans(
            input_ids,
            self.facial_expression_marker_ids,
            self.vocal_tone_marker_ids,
        )
        audio_spans = find_bounded_content_spans(
            input_ids,
            self.vocal_tone_marker_ids,
            self.current_dialogue_marker_ids,
        )
        text_spans = find_optional_bounded_content_spans(
            input_ids,
            self.current_dialogue_marker_ids,
            self.output_marker_ids,
        )
        return {
            "visual": visual_spans,
            "text": text_spans,
            "audio": audio_spans,
        }

    def _extract_baseline_class_scores(
        self,
        outputs,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        valid_label_mask = labels.ne(-100)
        if not valid_label_mask.any(dim=1).all():
            raise RuntimeError(
                "Every late-fusion sample must contain a response label"
            )
        first_label_positions = valid_label_mask.float().argmax(dim=1)
        prediction_positions = (first_label_positions - 1).clamp_min(0)
        batch_indices = torch.arange(
            labels.shape[0],
            device=outputs.logits.device,
        )
        next_token_logits = outputs.logits[
            batch_indices,
            prediction_positions.to(outputs.logits.device),
        ]
        token_ids = torch.tensor(
            self.label_first_token_ids,
            dtype=torch.long,
            device=next_token_logits.device,
        )
        class_scores = next_token_logits.index_select(-1, token_ids)
        class_prob = F.softmax(class_scores.float(), dim=-1)
        confidence, predicted_class = class_prob.max(dim=-1)
        baseline_proxy = torch.zeros_like(class_prob)
        baseline_proxy.scatter_(
            1,
            predicted_class.unsqueeze(-1),
            (0.5 + 0.5 * confidence).unsqueeze(-1),
        )
        return baseline_proxy

    @staticmethod
    def _different_label_indices(labels: torch.Tensor) -> torch.Tensor:
        batch_size = labels.shape[0]
        indices = torch.arange(batch_size, device=labels.device)
        negative_indices = indices.clone()
        for row in range(batch_size):
            candidates = indices[labels != labels[row]]
            if candidates.numel() > 0:
                negative_indices[row] = candidates[row % candidates.numel()]
        return negative_indices

    def _pool_audio_descriptions(self, model, descriptions):
        if descriptions is None:
            raise RuntimeError(
                "prompt residual mode requires the original audio descriptions"
            )
        tokenized = self._tokenizer(
            list(descriptions),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=192,
        )
        embedding_layer = model.get_input_embeddings()
        embedding_device = embedding_layer.weight.device
        description_ids = tokenized["input_ids"].to(embedding_device)
        description_mask = tokenized["attention_mask"].to(embedding_device)
        description_embeds = embedding_layer(description_ids)
        mask = description_mask.to(description_embeds.dtype).unsqueeze(-1)
        return (description_embeds * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

    def _find_facs_span(self, input_ids: torch.Tensor, face_desc: str):
        if not face_desc or "[No Visual" in face_desc or "[Camera" in face_desc:
            return 0, 0
        desc_ids = self._tokenizer.encode(face_desc, add_special_tokens=False)
        if len(desc_ids) == 0:
            return 0, 0
        seq = input_ids.tolist()
        for pos in range(len(seq) - len(desc_ids) + 1):
            if seq[pos:pos + len(desc_ids)] == desc_ids:
                return pos, pos + len(desc_ids)
        return 0, 0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        core_model = unwrap_parallel_model(model)
        clip_embs_batch = inputs.pop("clip_emb", None)
        face_descs_batch = inputs.pop("face_desc", None)
        face_embs_batch = inputs.pop("face_emb", None)
        audio_descs_batch = inputs.pop("audio_desc", None)
        has_real_batch = inputs.pop("has_real_face", None)
        has_face_evidence = inputs.pop("has_face_evidence", None)
        raw_audio_embs = inputs.pop("raw_audio_emb", None)
        has_raw_audio = inputs.pop("has_raw_audio", None)
        emotion_ids = inputs.pop("emotion_id", None)

        original_input_ids = inputs["input_ids"]
        original_labels = inputs["labels"]
        prefix_len = 0
        audio_coverage_loss = torch.tensor(
            0.0,
            device=original_input_ids.device,
        )
        audio_delta_loss = torch.tensor(
            0.0,
            device=original_input_ids.device,
        )
        face_gate_loss = torch.tensor(
            0.0,
            device=original_input_ids.device,
        )
        needs_hidden_states = (
            self.clip_align_enabled
            or self.raw_audio_aux_weight > 0
            or self.raw_audio_scl_weight > 0
        )
        if self.face_audio_late_fusion_enabled:
            if raw_audio_embs is None or face_embs_batch is None:
                raise RuntimeError(
                    "face-audio late fusion requires raw_audio_emb and face_emb"
                )
            if emotion_ids is None:
                raise RuntimeError(
                    "face-audio late fusion requires emotion_id labels"
                )
            outputs = model(**inputs, output_hidden_states=False)
            baseline_scores = self._extract_baseline_class_scores(
                outputs,
                original_labels,
            )
            late_head = core_model.face_audio_late_fusion_head
            late_device = next(late_head.parameters()).device
            labels = emotion_ids.to(late_device)
            has_audio_tensor = torch.as_tensor(
                (
                    has_raw_audio
                    if has_raw_audio is not None
                    else [True] * labels.shape[0]
                ),
                dtype=torch.bool,
                device=late_device,
            )
            has_face_tensor = torch.as_tensor(
                (
                    has_face_evidence
                    if has_face_evidence is not None
                    else [True] * labels.shape[0]
                ),
                dtype=torch.bool,
                device=late_device,
            )
            late_outputs = late_head(
                raw_audio_embs.to(late_device),
                face_embs_batch.to(late_device),
                baseline_scores.to(late_device),
                has_audio=has_audio_tensor,
                has_face=has_face_tensor,
                fusion_scale=self.face_audio_late_fusion_scale,
            )
            valid_audio = has_audio_tensor
            valid_face = has_face_tensor
            valid_pair = valid_audio & valid_face

            late_audio_loss = (
                F.cross_entropy(
                    late_outputs["audio_logits"][valid_audio],
                    labels[valid_audio],
                )
                if valid_audio.any()
                else late_outputs["audio_logits"].sum() * 0.0
            )
            late_face_loss = (
                F.cross_entropy(
                    late_outputs["face_logits"][valid_face],
                    labels[valid_face],
                )
                if valid_face.any()
                else late_outputs["face_logits"].sum() * 0.0
            )
            late_fusion_loss = (
                F.cross_entropy(
                    late_outputs["fused_logits"][valid_pair],
                    labels[valid_pair],
                )
                if valid_pair.any()
                else late_outputs["fused_logits"].sum() * 0.0
            )
            late_delta_loss = (
                late_outputs["audio_delta_logits"][valid_audio]
                .float()
                .square()
                .mean()
                if valid_audio.any()
                else late_outputs["audio_delta_logits"].sum() * 0.0
            )

            late_gate_loss = late_outputs["gate_logits"].sum() * 0.0
            late_gold_gate = late_outputs["class_gate"].sum() * 0.0
            late_negative_gate = late_outputs["class_gate"].sum() * 0.0
            late_help_target = late_outputs["class_gate"].sum() * 0.0
            if valid_pair.any():
                row_indices = torch.arange(
                    labels.shape[0],
                    device=late_device,
                )
                gold_gate = late_outputs["class_gate"][
                    row_indices,
                    labels,
                ]
                baseline_prob = F.softmax(
                    baseline_scores.to(late_device).float(),
                    dim=-1,
                )
                audio_prob = F.softmax(
                    late_outputs["audio_logits"].detach().float(),
                    dim=-1,
                )
                face_prob = F.softmax(
                    late_outputs["face_logits"].detach().float(),
                    dim=-1,
                )
                baseline_gold = baseline_prob[row_indices, labels]
                audio_gold = audio_prob[row_indices, labels]
                face_gold = face_prob[row_indices, labels]
                help_target = (
                    (1.0 - baseline_gold)
                    * torch.sqrt((audio_gold * face_gold).clamp_min(1e-8))
                ).clamp(0.0, 1.0)

                positive_gate_loss = F.binary_cross_entropy(
                    gold_gate[valid_pair].float(),
                    help_target[valid_pair],
                )
                non_gold_mask = torch.ones_like(
                    late_outputs["class_gate"],
                    dtype=torch.bool,
                )
                non_gold_mask[row_indices, labels] = False
                non_gold_mask &= valid_pair.unsqueeze(-1)
                non_gold_gate_loss = (
                    F.binary_cross_entropy(
                        late_outputs["class_gate"][non_gold_mask].float(),
                        torch.zeros_like(
                            late_outputs["class_gate"][non_gold_mask].float()
                        ),
                    )
                    if non_gold_mask.any()
                    else positive_gate_loss * 0.0
                )

                negative_indices = self._different_label_indices(labels)
                negative_outputs = late_head(
                    raw_audio_embs.to(late_device),
                    face_embs_batch.to(late_device)[negative_indices],
                    baseline_scores.to(late_device),
                    has_audio=has_audio_tensor,
                    has_face=has_face_tensor[negative_indices],
                    fusion_scale=self.face_audio_late_fusion_scale,
                )
                shuffled_valid = (
                    valid_audio
                    & has_face_tensor[negative_indices]
                    & labels.ne(labels[negative_indices])
                )
                shuffled_gate_loss = (
                    F.binary_cross_entropy_with_logits(
                        negative_outputs["gate_logits"][
                            row_indices[shuffled_valid],
                            labels[shuffled_valid],
                        ].float(),
                        torch.zeros_like(
                            negative_outputs["gate_logits"][
                                row_indices[shuffled_valid],
                                labels[shuffled_valid],
                            ].float()
                        ),
                    )
                    if shuffled_valid.any()
                    else positive_gate_loss * 0.0
                )
                late_gate_loss = (
                    positive_gate_loss
                    + 0.25 * non_gold_gate_loss
                    + 0.50 * shuffled_gate_loss
                )
                late_gold_gate = gold_gate[valid_pair].mean()
                late_negative_gate = (
                    negative_outputs["class_gate"][
                        row_indices[shuffled_valid],
                        labels[shuffled_valid],
                    ].mean()
                    if shuffled_valid.any()
                    else late_gold_gate * 0.0
                )
                late_help_target = help_target[valid_pair].mean()

            max_steps = max(int(getattr(self.state, "max_steps", 0)), 1)
            warmup_steps = (
                max(
                    1,
                    int(
                        round(
                            FACE_AUDIO_LATE_WARMUP_RATIO * max_steps
                        )
                    ),
                )
                if FACE_AUDIO_LATE_WARMUP_RATIO > 0
                else 0
            )
            gate_is_warming_up = (
                model.training and self.state.global_step < warmup_steps
            )
            total_loss = (
                self.face_audio_late_audio_weight * late_audio_loss
                + self.face_audio_late_face_weight * late_face_loss
            )
            if not gate_is_warming_up:
                total_loss = (
                    total_loss
                    + late_fusion_loss
                    + self.face_audio_late_gate_weight * late_gate_loss
                    + self.face_audio_late_delta_weight * late_delta_loss
                )
            if model.training:
                self.total_late_fusion_loss += late_fusion_loss.detach().item()
                self.total_late_audio_loss += late_audio_loss.detach().item()
                self.total_late_face_loss += late_face_loss.detach().item()
                self.total_late_gate_loss += late_gate_loss.detach().item()
                self.total_late_gold_gate += late_gold_gate.detach().item()
                self.total_late_negative_gate += (
                    late_negative_gate.detach().item()
                )
                self.total_late_help_target += late_help_target.detach().item()
                self.cur_step_count += 1
            return (
                (total_loss, outputs)
                if return_outputs
                else total_loss
            )
        if self.residual_fusion_enabled:
            if raw_audio_embs is None:
                raise RuntimeError("residual fusion is enabled but raw_audio_emb is missing from the batch")
            head_device = next(core_model.audio_residual_head.parameters()).device
            audio_logits = core_model.audio_residual_head(raw_audio_embs.to(head_device))
            if emotion_ids is None:
                raise RuntimeError("residual fusion requires emotion_id labels")
            if has_raw_audio is None:
                valid_audio = torch.ones(
                    audio_logits.shape[0],
                    dtype=torch.bool,
                    device=audio_logits.device,
                )
            elif isinstance(has_raw_audio, torch.Tensor):
                valid_audio = has_raw_audio.to(audio_logits.device).bool()
            else:
                valid_audio = torch.tensor(
                    has_raw_audio,
                    dtype=torch.bool,
                    device=audio_logits.device,
                )
            if not valid_audio.any():
                residual_loss = audio_logits.sum() * 0.0
            else:
                class_weights = self.residual_class_weights
                if class_weights is not None:
                    class_weights = class_weights.to(
                        device=audio_logits.device,
                        dtype=audio_logits.dtype,
                    )
                residual_loss = F.cross_entropy(
                    audio_logits[valid_audio],
                    emotion_ids.to(audio_logits.device)[valid_audio],
                    weight=class_weights,
                )
            residual_loss = residual_loss * self.raw_audio_residual_loss_weight
            if model.training:
                self.total_audio_residual_loss += residual_loss.detach().item()
                self.cur_step_count += 1
            return (residual_loss, {"logits": audio_logits}) if return_outputs else residual_loss

        if self.prompt_residual_enabled:
            if raw_audio_embs is None:
                raise RuntimeError(
                    "prompt residual mode is enabled but raw_audio_emb is missing"
                )
            description_emb = self._pool_audio_descriptions(
                core_model,
                audio_descs_batch,
            )
            projector = core_model.audio_prompt_residual_projector
            projector_device = next(projector.parameters()).device
            routed_evidence = None
            if self.face_validated_prompt_residual:
                if face_embs_batch is not None:
                    face_emb = face_embs_batch
                else:
                    if face_descs_batch is None:
                        raise RuntimeError(
                            "face-validated prompt residual requires face evidence"
                        )
                    face_emb = self._pool_audio_descriptions(
                        core_model,
                        face_descs_batch,
                    )
                if isinstance(projector, VisionAnchoredEvidenceRouter):
                    routed_evidence = projector(
                        raw_audio_embs.to(projector_device),
                        description_emb.to(projector_device),
                        face_emb.to(projector_device),
                        has_face=has_face_evidence,
                        **router_inputs(projector, core_model, inputs["input_ids"], self._build_evidence_spans(inputs["input_ids"]), has_raw_audio),
                    )
                    residual_delta = routed_evidence["audio_delta"]
                    audio_latent = routed_evidence["audio_latent"]
                    covered_latent = routed_evidence["covered_latent"]
                    face_gate = routed_evidence["audio_gate"]
                else:
                    (
                        residual_delta,
                        audio_latent,
                        covered_latent,
                        face_gate,
                    ) = projector(
                        raw_audio_embs.to(projector_device),
                        description_emb.to(projector_device),
                        face_emb.to(projector_device),
                        has_face=has_face_evidence,
                    )
                valid_gate = torch.as_tensor(
                    (
                        has_raw_audio
                        if has_raw_audio is not None
                        else [True] * face_gate.shape[0]
                    ),
                    dtype=torch.bool,
                    device=face_gate.device,
                )
                if valid_gate.any():
                    face_gate_loss = face_gate[valid_gate].mean().to(
                        original_input_ids.device
                    )
            else:
                residual_delta, audio_latent, covered_latent = projector(
                    raw_audio_embs.to(projector_device),
                    description_emb.to(projector_device),
                    )
            text_embeds = core_model.get_input_embeddings()(inputs["input_ids"])
            if routed_evidence is not None:
                fused_embeds = add_evidence_to_spans(
                    text_embeds,
                    {
                        "visual": routed_evidence["visual_delta"],
                        "text": routed_evidence["text_delta"],
                        "audio": routed_evidence["audio_delta"],
                    },
                    self._build_evidence_spans(inputs["input_ids"]),
                    has_audio=has_raw_audio,
                    has_face=has_face_evidence,
                    **injection_kwargs(projector),
                )
            else:
                vocal_spans = find_bounded_content_spans(
                    inputs["input_ids"],
                    self.vocal_tone_marker_ids,
                    self.current_dialogue_marker_ids,
                )
                fused_embeds = add_residual_to_spans(
                    text_embeds,
                    residual_delta,
                    vocal_spans,
                    has_audio=has_raw_audio,
                )
            fused_embeds = connect_auxiliary_parameters(fused_embeds, projector)
            outputs = model(inputs_embeds=tag_embeddings(fused_embeds, inputs["input_ids"]),
                            attention_mask=inputs["attention_mask"],
                            labels=inputs["labels"],
                            output_hidden_states=needs_hidden_states)
            if has_raw_audio is None:
                valid_audio = torch.ones(
                    audio_latent.shape[0],
                    dtype=torch.bool,
                    device=audio_latent.device,
                )
            else:
                valid_audio = torch.as_tensor(
                    has_raw_audio,
                    dtype=torch.bool,
                    device=audio_latent.device,
                )
            if valid_audio.any():
                audio_coverage_loss = (
                    1.0
                    - F.cosine_similarity(
                        covered_latent[valid_audio].float(),
                        audio_latent[valid_audio].detach().float(),
                        dim=-1,
                    ).mean()
                ).to(outputs.loss.device)
                audio_delta_loss = (
                    residual_delta[valid_audio].float().square().mean()
                ).to(outputs.loss.device)
        elif self.raw_audio_enabled:
            if raw_audio_embs is None:
                raise RuntimeError("raw audio is enabled but raw_audio_emb is missing from the batch")
            prefixed_inputs, prefix_len = prepend_audio_prefix(
                core_model,
                inputs["input_ids"],
                inputs["attention_mask"],
                inputs["labels"],
                raw_audio_embs,
                has_raw_audio,
            )
            outputs = model(**prefixed_inputs, output_hidden_states=needs_hidden_states)
        else:
            outputs = model(**inputs, output_hidden_states=needs_hidden_states)
        ce_loss = outputs.loss
        align_loss = torch.tensor(0.0, device=ce_loss.device)
        audio_aux_loss = torch.tensor(0.0, device=ce_loss.device)
        audio_scl_loss = torch.tensor(0.0, device=ce_loss.device)

        if (
            self.raw_audio_enabled
            and not self.prompt_residual_enabled
            and outputs.hidden_states is not None
        ):
            audio_hidden = outputs.hidden_states[-1][:, :prefix_len]
            if has_raw_audio is None:
                has_raw_audio_tensor = torch.ones(
                    audio_hidden.shape[0],
                    dtype=torch.bool,
                    device=audio_hidden.device,
                )
            elif isinstance(has_raw_audio, torch.Tensor):
                has_raw_audio_tensor = has_raw_audio.to(audio_hidden.device).bool()
            else:
                has_raw_audio_tensor = torch.tensor(
                    has_raw_audio,
                    dtype=torch.bool,
                    device=audio_hidden.device,
                )
            valid_audio = has_raw_audio_tensor
            if valid_audio.any() and emotion_ids is not None:
                audio_repr = audio_hidden.mean(dim=1)
                valid_repr = audio_repr[valid_audio]
                valid_labels = emotion_ids.to(audio_hidden.device)[valid_audio]
                if self.raw_audio_aux_weight > 0:
                    head_dtype = core_model.audio_emotion_head.weight.dtype
                    logits = core_model.audio_emotion_head(valid_repr.to(dtype=head_dtype))
                    audio_aux_loss = F.cross_entropy(logits, valid_labels)
                if self.raw_audio_scl_weight > 0:
                    audio_scl_loss = supervised_contrastive_loss(
                        valid_repr,
                        valid_labels,
                        temperature=self.raw_audio_scl_temperature,
                    ).to(ce_loss.device)

        if not self.clip_align_enabled:
            total_loss = (
                ce_loss
                + self.prompt_residual_coverage_weight * audio_coverage_loss
                + self.prompt_residual_delta_weight * audio_delta_loss
                + self.face_validation_sparsity_weight * face_gate_loss
                + self.raw_audio_aux_weight * audio_aux_loss
                + self.raw_audio_scl_weight * audio_scl_loss
            )
            if model.training:
                self.total_ce_loss += ce_loss.detach().item()
                self.total_align_loss += align_loss.detach().item()
                self.total_audio_aux_loss += audio_aux_loss.detach().item()
                self.total_audio_scl_loss += audio_scl_loss.detach().item()
                self.total_audio_coverage_loss += audio_coverage_loss.detach().item()
                self.total_audio_delta_loss += audio_delta_loss.detach().item()
                self.total_face_gate_loss += face_gate_loss.detach().item()
                if self.face_validated_prompt_residual:
                    self.total_face_gate_value += face_gate.detach().mean().item()
                self.cur_step_count += 1
            return (total_loss, outputs) if return_outputs else total_loss

        inputs["clip_emb"] = clip_embs_batch
        inputs["face_desc"] = face_descs_batch
        inputs["has_real_face"] = has_real_batch

        batch_size = original_input_ids.shape[0]
        facs_vecs, clip_embs_list = [], []

        for i in range(batch_size):
            seq = original_input_ids[i]

            face_desc = inputs["face_desc"][i] if i < len(inputs["face_desc"]) else ""
            facs_start, facs_end = self._find_facs_span(seq, face_desc)
            if facs_end > facs_start:
                facs_vec = outputs.hidden_states[-1][
                    i,
                    prefix_len + facs_start:prefix_len + facs_end,
                ].mean(dim=0)
            else:
                prompt_mask = original_labels[i] == -100
                if prompt_mask.any():
                    prompt_indices = torch.where(prompt_mask)[0] + prefix_len
                    facs_vec = outputs.hidden_states[-1][i, prompt_indices].mean(dim=0)
                else:
                    continue

            has_real = inputs["has_real_face"][i] if "has_real_face" in inputs else False
            if not has_real:
                continue

            facs_vecs.append(facs_vec)
            clip_embs_list.append(inputs["clip_emb"][i])
        if len(facs_vecs) >= 2:
            facs_stacked = torch.stack(facs_vecs)
            
            core_model = unwrap_parallel_model(self.model)
            proj_device = next(core_model.projector.parameters()).device
            
            facs_stacked = facs_stacked.to(proj_device)
            clip_stacked = torch.stack(clip_embs_list).to(proj_device) 
            
            facs_projected = core_model.projector(facs_stacked)

            q = F.normalize(facs_projected, p=2, dim=1)
            k = F.normalize(clip_stacked, p=2, dim=1)

            sim = torch.matmul(q, k.T) / self.align_temperature
            labels = torch.arange(len(facs_vecs), device=proj_device)
            
            raw_align_loss = (F.cross_entropy(sim, labels) +
                              F.cross_entropy(sim.T, labels)) / 2
            
            align_loss = raw_align_loss.to(ce_loss.device)
            
        total_loss = (
            ce_loss
            + self.align_weight * align_loss
            + self.prompt_residual_coverage_weight * audio_coverage_loss
            + self.prompt_residual_delta_weight * audio_delta_loss
            + self.face_validation_sparsity_weight * face_gate_loss
            + self.raw_audio_aux_weight * audio_aux_loss
            + self.raw_audio_scl_weight * audio_scl_loss
        )



        if model.training:
            self.total_ce_loss += ce_loss.detach().item()
            self.total_align_loss += align_loss.detach().item()
            self.total_audio_aux_loss += audio_aux_loss.detach().item()
            self.total_audio_scl_loss += audio_scl_loss.detach().item()
            self.total_audio_coverage_loss += audio_coverage_loss.detach().item()
            self.total_audio_delta_loss += audio_delta_loss.detach().item()
            self.total_face_gate_loss += face_gate_loss.detach().item()
            if self.face_validated_prompt_residual:
                self.total_face_gate_value += face_gate.detach().mean().item()
            self.cur_step_count += 1

        return (total_loss, outputs) if return_outputs else total_loss

    def log(self, logs: dict, start_time=None) -> None:
        core_model = unwrap_parallel_model(self.model)
        if self.cur_step_count > 0:
            logs["ce_loss"] = round(self.total_ce_loss / self.cur_step_count, 4)
            logs["align_loss"] = round(self.total_align_loss / self.cur_step_count, 4)
            logs["audio_aux_loss"] = round(self.total_audio_aux_loss / self.cur_step_count, 4)
            logs["audio_scl_loss"] = round(self.total_audio_scl_loss / self.cur_step_count, 4)
            logs["audio_coverage_loss"] = round(self.total_audio_coverage_loss / self.cur_step_count, 4)
            logs["audio_delta_loss"] = round(self.total_audio_delta_loss / self.cur_step_count, 4)
            logs["face_gate_sparsity_loss"] = round(
                self.total_face_gate_loss / self.cur_step_count,
                4,
            )
            if self.face_validated_prompt_residual:
                logs["face_validation_gate"] = round(
                    self.total_face_gate_value / self.cur_step_count,
                    4,
                )
            if self.face_audio_late_fusion_enabled:
                logs["late_fusion_loss"] = round(
                    self.total_late_fusion_loss / self.cur_step_count,
                    4,
                )
                logs["late_audio_loss"] = round(
                    self.total_late_audio_loss / self.cur_step_count,
                    4,
                )
                logs["late_face_loss"] = round(
                    self.total_late_face_loss / self.cur_step_count,
                    4,
                )
                logs["late_gate_loss"] = round(
                    self.total_late_gate_loss / self.cur_step_count,
                    4,
                )
                logs["late_gold_gate"] = round(
                    self.total_late_gold_gate / self.cur_step_count,
                    4,
                )
                logs["late_shuffled_gate"] = round(
                    self.total_late_negative_gate / self.cur_step_count,
                    4,
                )
                logs["late_help_target"] = round(
                    self.total_late_help_target / self.cur_step_count,
                    4,
                )
        else:
            logs["ce_loss"] = 0.0
            logs["align_loss"] = 0.0
            logs["audio_aux_loss"] = 0.0
            logs["audio_scl_loss"] = 0.0
            logs["audio_coverage_loss"] = 0.0
            logs["audio_delta_loss"] = 0.0
            logs["face_gate_sparsity_loss"] = 0.0
        if self.residual_fusion_enabled:
            logs["audio_residual_loss"] = round(self.total_audio_residual_loss / self.cur_step_count, 4) if self.cur_step_count > 0 else 0.0
            if (
                hasattr(core_model, "audio_residual_head")
                and getattr(core_model.audio_residual_head, "gate_logit", None) is not None
            ):
                gate = torch.sigmoid(core_model.audio_residual_head.gate_logit.detach())
                logs["audio_residual_gate"] = round(float(gate.cpu()), 4)
        if (
            self.raw_audio_enabled
            and hasattr(core_model, "audio_projector")
            and getattr(core_model.audio_projector, "gate_logit", None) is not None
        ):
            gate = torch.sigmoid(core_model.audio_projector.gate_logit.detach())
            logs["audio_gate"] = round(float(gate.cpu()), 4)
        if (
            self.prompt_residual_enabled
            and not self.face_validated_prompt_residual
            and hasattr(core_model, "audio_prompt_residual_projector")
        ):
            gate = torch.sigmoid(
                core_model.audio_prompt_residual_projector.gate_logit.detach()
            )
            logs["audio_prompt_residual_gate"] = round(float(gate.cpu()), 4)
        self.total_ce_loss = 0.0
        self.total_align_loss = 0.0
        self.total_audio_aux_loss = 0.0
        self.total_audio_scl_loss = 0.0
        self.total_audio_residual_loss = 0.0
        self.total_audio_coverage_loss = 0.0
        self.total_audio_delta_loss = 0.0
        self.total_face_gate_loss = 0.0
        self.total_face_gate_value = 0.0
        self.total_late_fusion_loss = 0.0
        self.total_late_audio_loss = 0.0
        self.total_late_face_loss = 0.0
        self.total_late_gate_loss = 0.0
        self.total_late_gold_gate = 0.0
        self.total_late_negative_gate = 0.0
        self.total_late_help_target = 0.0
        self.cur_step_count = 0
        super().log(logs, start_time)


def main():
    global OUTPUT_DIR
    ensure_output_dirs()
    seed_everything(int(os.environ.get("VAER_TRAIN_SEED", "42")))

    clip_align_enabled = clip_alignment_enabled()
    raw_audio_is_enabled = raw_audio_enabled()
    print(f"CLIP/FACS alignment enabled: {clip_align_enabled}")
    print(f"Raw audio enabled: {raw_audio_is_enabled}")
    if FACE_AUDIO_LATE_FUSION_ENABLED and not raw_audio_is_enabled:
        raise ValueError(
            "MELD_FACE_AUDIO_LATE_FUSION=1 requires "
            "NEWWORK_ENABLE_RAW_AUDIO=1"
        )
    if FACE_AUDIO_LATE_FUSION_ENABLED and (
        PROMPT_RESIDUAL_ENABLED or RESIDUAL_FUSION_ENABLED
    ):
        raise ValueError(
            "Face-audio late fusion is a separate experiment from prompt "
            "residual and residual fusion"
        )
    if FACE_AUDIO_LATE_FUSION_ENABLED and clip_align_enabled:
        raise ValueError(
            "MELD_FACE_AUDIO_LATE_FUSION=1 expects "
            "NEWWORK_ENABLE_CLIP_ALIGN=0"
        )
    if FACE_AUDIO_LATE_FUSION_ENABLED and (
        RAW_AUDIO_AUX_WEIGHT > 0 or RAW_AUDIO_SCL_WEIGHT > 0
    ):
        raise ValueError(
            "Face-audio late fusion has its own auxiliary losses; set "
            "MELD_RAW_AUDIO_AUX_WEIGHT=0 and "
            "MELD_RAW_AUDIO_SCL_WEIGHT=0"
        )
    for name, value in [
        ("MELD_FACE_AUDIO_LATE_AUDIO_WEIGHT", FACE_AUDIO_LATE_AUDIO_WEIGHT),
        ("MELD_FACE_AUDIO_LATE_FACE_WEIGHT", FACE_AUDIO_LATE_FACE_WEIGHT),
        ("MELD_FACE_AUDIO_LATE_GATE_WEIGHT", FACE_AUDIO_LATE_GATE_WEIGHT),
        ("MELD_FACE_AUDIO_LATE_DELTA_WEIGHT", FACE_AUDIO_LATE_DELTA_WEIGHT),
    ]:
        if value < 0:
            raise ValueError(f"{name} must be >= 0")
    if not 0.0 <= FACE_AUDIO_LATE_WARMUP_RATIO <= 1.0:
        raise ValueError(
            "MELD_FACE_AUDIO_LATE_WARMUP_RATIO must be in [0, 1]"
        )
    if TRAIN_AUDIO_ONLY and not raw_audio_is_enabled:
        raise ValueError("MELD_TRAIN_AUDIO_ONLY=1 requires NEWWORK_ENABLE_RAW_AUDIO=1")
    if TRAIN_AUDIO_ONLY and clip_align_enabled:
        raise ValueError("MELD_TRAIN_AUDIO_ONLY=1 expects NEWWORK_ENABLE_CLIP_ALIGN=0")
    if RESIDUAL_FUSION_ENABLED and not raw_audio_is_enabled:
        raise ValueError("MELD_RAW_AUDIO_RESIDUAL_FUSION=1 requires NEWWORK_ENABLE_RAW_AUDIO=1")
    if PROMPT_RESIDUAL_ENABLED and not raw_audio_is_enabled:
        raise ValueError(
            "MELD_RAW_AUDIO_PROMPT_RESIDUAL=1 requires NEWWORK_ENABLE_RAW_AUDIO=1"
        )
    if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED and not PROMPT_RESIDUAL_ENABLED:
        raise ValueError(
            "MELD_FACE_VALIDATED_PROMPT_RESIDUAL=1 requires "
            "MELD_RAW_AUDIO_PROMPT_RESIDUAL=1"
        )
    if PROMPT_RESIDUAL_ENABLED and RESIDUAL_FUSION_ENABLED:
        raise ValueError(
            "Prompt residual and late residual fusion are separate experiments; "
            "enable only one of them."
        )
    if RESIDUAL_FUSION_ENABLED and clip_align_enabled:
        raise ValueError("MELD_RAW_AUDIO_RESIDUAL_FUSION=1 expects NEWWORK_ENABLE_CLIP_ALIGN=0")
    if PROMPT_RESIDUAL_ENABLED and (
        RAW_AUDIO_AUX_WEIGHT > 0 or RAW_AUDIO_SCL_WEIGHT > 0
    ):
        raise ValueError(
            "Prompt residual mode does not use prefix auxiliary/SCL losses; "
            "set both weights to 0."
        )
    if WARM_START_ADAPTER:
        print(f"Warm-start adapter: {WARM_START_ADAPTER}")
        print(f"Freeze warm-start LoRA: {FREEZE_WARM_START_LORA}")
        print(f"Train audio modules only: {TRAIN_AUDIO_ONLY}")
    print(f"Context turns: {CONTEXT_TURNS}")
    print(f"Train face cues: {TRAIN_FACE_JSON}")
    print(f"Train audio cues: {TRAIN_AUDIO_JSON}")
    print(f"Dev face cues: {DEV_FACE_JSON}")
    print(f"Dev audio cues: {DEV_AUDIO_JSON}")
    if RESIDUAL_FUSION_ENABLED:
        print(f"Residual fusion enabled: {RESIDUAL_FUSION_ENABLED}")
        print(f"Residual fusion alpha: {RESIDUAL_FUSION_ALPHA}")
        print(f"Residual fusion loss weight: {RESIDUAL_FUSION_LOSS_WEIGHT}")
        print(f"Residual class-balanced loss: {RESIDUAL_CLASS_BALANCED}")
    if PROMPT_RESIDUAL_ENABLED:
        print("Description-conditioned audio prompt residual enabled: True")
        print(f"Prompt residual gate init: {PROMPT_RESIDUAL_GATE_INIT}")
        print(
            "Prompt residual coverage loss weight: "
            f"{PROMPT_RESIDUAL_COVERAGE_WEIGHT}"
        )
        print(
            "Prompt residual delta loss weight: "
            f"{PROMPT_RESIDUAL_DELTA_WEIGHT}"
        )
        print(
            "Allow missing train/dev face cues: "
            f"{PROMPT_RESIDUAL_ALLOW_MISSING_FACE_CUES}"
        )
        if PROMPT_RESIDUAL_ALLOW_MISSING_FACE_CUES:
            print(
                "WARNING: prompt-residual training will use fallback facial "
                "descriptions; this is an audio-residual ablation, not the "
                "full multimodal experiment."
            )
        if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED:
            print("Face-validated prompt residual enabled: True")
            print(f"Train face embeddings: {TRAIN_FACE_EMB_PATH}")
            print(f"Dev face embeddings: {DEV_FACE_EMB_PATH}")
            print(f"Face validation gate init: {FACE_VALIDATION_GATE_INIT}")
            print(
                "Face validation missing-face gate: "
                f"{FACE_VALIDATION_MISSING_GATE}"
            )
            print(
                "Face validation sparsity loss weight: "
                f"{FACE_VALIDATION_SPARSITY_WEIGHT}"
            )
    if FACE_AUDIO_LATE_FUSION_ENABLED:
        print("Face-validated audio late fusion enabled: True")
        print(f"Late-fusion face embeddings: {TRAIN_FACE_EMB_PATH}")
        print(
            "Late-fusion dimensions: "
            f"bottleneck={FACE_AUDIO_LATE_BOTTLENECK_DIM}, "
            f"gate_hidden={FACE_AUDIO_LATE_GATE_HIDDEN_DIM}"
        )
        print(
            "Late-fusion weights: "
            f"audio={FACE_AUDIO_LATE_AUDIO_WEIGHT}, "
            f"face={FACE_AUDIO_LATE_FACE_WEIGHT}, "
            f"gate={FACE_AUDIO_LATE_GATE_WEIGHT}, "
            f"delta={FACE_AUDIO_LATE_DELTA_WEIGHT}"
        )
        print(
            "Late-fusion gate: "
            f"init={FACE_AUDIO_LATE_GATE_INIT}, "
            f"scale={FACE_AUDIO_LATE_FUSION_SCALE}, "
            f"warmup={FACE_AUDIO_LATE_WARMUP_RATIO}"
        )
    train_audio_embeddings = None
    dev_audio_embeddings = None
    raw_audio_dim = None
    train_face_embeddings = None
    dev_face_embeddings = None
    face_validation_dim = None
    if raw_audio_is_enabled:
        train_audio_embeddings, raw_audio_dim, train_audio_meta = load_audio_embedding_table(
            TRAIN_RAW_AUDIO_EMB_PATH
        )
        dev_audio_embeddings, dev_audio_dim, dev_audio_meta = load_audio_embedding_table(
            DEV_RAW_AUDIO_EMB_PATH
        )
        if dev_audio_dim != raw_audio_dim:
            raise ValueError(
                f"Train/dev raw audio dims differ: {raw_audio_dim} != {dev_audio_dim}"
            )
        print(
            f"Loaded raw audio embeddings: train={len(train_audio_embeddings)} "
            f"dev={len(dev_audio_embeddings)} dim={raw_audio_dim}"
        )
        print(f"Train audio encoder: {train_audio_meta.get('model_id', 'unknown')}")
        print(f"Dev audio encoder: {dev_audio_meta.get('model_id', 'unknown')}")
    if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED or FACE_AUDIO_LATE_FUSION_ENABLED:
        train_face_embeddings, face_validation_dim, train_face_meta = (
            load_audio_embedding_table(TRAIN_FACE_EMB_PATH)
        )
        dev_face_embeddings, dev_face_dim, dev_face_meta = (
            load_audio_embedding_table(DEV_FACE_EMB_PATH)
        )
        if dev_face_dim != face_validation_dim:
            raise ValueError(
                "Train/dev face embedding dims differ: "
                f"{face_validation_dim} != {dev_face_dim}"
            )
        print(
            "Loaded direct-face embeddings: "
            f"train={len(train_face_embeddings)} "
            f"dev={len(dev_face_embeddings)} dim={face_validation_dim}"
        )
        print(
            "Train face encoder: "
            f"{train_face_meta.get('model_id', 'unknown')}"
        )
        print(
            "Dev face encoder: "
            f"{dev_face_meta.get('model_id', 'unknown')}"
        )
    print("Loading datasets for FACS alignment...")
    train_dataset = build_instruction_dataset(
        TRAIN_CSV,
        TRAIN_FACE_JSON,
        TRAIN_AUDIO_JSON,
        CLIP_EMB_PATH if clip_align_enabled else None,
        train_audio_embeddings,
        raw_audio_dim,
        train_face_embeddings,
        face_validation_dim,
        require_visual_cues=(
            not RESIDUAL_FUSION_ENABLED
            and not FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
            and not FACE_AUDIO_LATE_FUSION_ENABLED
            and not (
                PROMPT_RESIDUAL_ENABLED
                and PROMPT_RESIDUAL_ALLOW_MISSING_FACE_CUES
            )
        ),
        require_audio_cues=not RESIDUAL_FUSION_ENABLED,
        min_face_coverage=(
            PROMPT_RESIDUAL_MIN_FACE_COVERAGE
            if (
                PROMPT_RESIDUAL_ENABLED
                and not FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
                and not PROMPT_RESIDUAL_ALLOW_MISSING_FACE_CUES
            )
            else 0.0
        ),
        min_audio_coverage=(
            PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE
            if PROMPT_RESIDUAL_ENABLED
            else 0.0
        ),
    )
    dev_dataset = build_instruction_dataset(
        DEV_CSV,
        DEV_FACE_JSON,
        DEV_AUDIO_JSON,
        CLIP_EMB_PATH if clip_align_enabled else None,
        dev_audio_embeddings,
        raw_audio_dim,
        dev_face_embeddings,
        face_validation_dim,
        require_visual_cues=(
            not RESIDUAL_FUSION_ENABLED
            and not FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
            and not FACE_AUDIO_LATE_FUSION_ENABLED
            and not (
                PROMPT_RESIDUAL_ENABLED
                and PROMPT_RESIDUAL_ALLOW_MISSING_FACE_CUES
            )
        ),
        require_audio_cues=not RESIDUAL_FUSION_ENABLED,
        min_face_coverage=(
            PROMPT_RESIDUAL_MIN_FACE_COVERAGE
            if (
                PROMPT_RESIDUAL_ENABLED
                and not FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
                and not PROMPT_RESIDUAL_ALLOW_MISSING_FACE_CUES
            )
            else 0.0
        ),
        min_audio_coverage=(
            PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE
            if PROMPT_RESIDUAL_ENABLED
            else 0.0
        ),
    )
    if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED or FACE_AUDIO_LATE_FUSION_ENABLED:
        train_face_coverage = (
            sum(bool(value) for value in train_dataset["has_face_evidence"])
            / max(len(train_dataset), 1)
        )
        dev_face_coverage = (
            sum(bool(value) for value in dev_dataset["has_face_evidence"])
            / max(len(dev_dataset), 1)
        )
        print(
            "Direct-face embedding coverage: "
            f"train={train_face_coverage:.2%}, dev={dev_face_coverage:.2%}"
        )
        if train_face_coverage < FACE_VALIDATION_MIN_EMB_COVERAGE:
            raise ValueError(
                f"Train face embedding coverage {train_face_coverage:.2%} is "
                f"below {FACE_VALIDATION_MIN_EMB_COVERAGE:.2%}"
            )
        if dev_face_coverage < FACE_VALIDATION_MIN_EMB_COVERAGE:
            raise ValueError(
                f"Dev face embedding coverage {dev_face_coverage:.2%} is "
                f"below {FACE_VALIDATION_MIN_EMB_COVERAGE:.2%}"
            )
    residual_class_weights = None
    if RESIDUAL_FUSION_ENABLED and RESIDUAL_CLASS_BALANCED:
        emotion_ids = torch.tensor(train_dataset["emotion_id"], dtype=torch.long)
        has_audio = torch.tensor(train_dataset["has_raw_audio"], dtype=torch.bool)
        counts = torch.bincount(
            emotion_ids[has_audio],
            minlength=len(EMOTIONS),
        ).float()
        residual_class_weights = counts.clamp_min(1.0).pow(
            -RESIDUAL_CLASS_WEIGHT_POWER
        )
        residual_class_weights = residual_class_weights / residual_class_weights.mean()
        residual_class_weights = residual_class_weights.clamp(
            max=RESIDUAL_CLASS_WEIGHT_MAX
        )
        print(f"Residual class counts: {counts.int().tolist()}")
        print(
            "Residual class weights: "
            f"{[round(float(value), 4) for value in residual_class_weights]}"
        )
    use_bf16 = use_bf16_training()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    print(f"Loading 4-bit quantized model: {MODEL_ID} ...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype
    )

    require_runtime(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    configure_tokenizer(tokenizer, MODEL_ID)
    train_dataset = prepare_sft_dataset(train_dataset, tokenizer)
    dev_dataset = prepare_sft_dataset(dev_dataset, tokenizer)
    tokenizer.pad_token = tokenizer.eos_token

    model = load_causal_lm(
        MODEL_ID,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map=resolve_training_device_map(),
        trust_remote_code=True
    )
    model = prepare_model_for_kbit_training(
        model, gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    if WARM_START_ADAPTER:
        print("Loading warm-start LoRA adapter...")
        model = PeftModel.from_pretrained(
            model,
            WARM_START_ADAPTER,
            is_trainable=not FREEZE_WARM_START_LORA,
        )
    else:
        print("Injecting LoRA adapter...")
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)


    if TRAIN_AUDIO_ONLY or RESIDUAL_FUSION_ENABLED or FACE_AUDIO_LATE_FUSION_ENABLED:
        freeze_model_parameters(model)

    torch.manual_seed(int(os.environ.get("VAER_TRAIN_SEED", "42")))
    if clip_align_enabled:
        model.projector = FACSToCLIPProjector(
            hidden_size=int(model.config.hidden_size),
            clip_dim=512,
        )
        model.projector.to(model.device)
    if raw_audio_is_enabled:
        if RESIDUAL_FUSION_ENABLED:
            if RAW_AUDIO_AUX_WEIGHT > 0 or RAW_AUDIO_SCL_WEIGHT > 0:
                raise ValueError(
                    "Residual fusion mode does not support audio aux / SCL losses; set them to 0."
                )
            model.audio_residual_head = AudioResidualFusionHead(
                audio_dim=raw_audio_dim,
                num_classes=len(EMOTIONS),
                bottleneck_dim=RESIDUAL_FUSION_BOTTLENECK_DIM,
                use_gate=RAW_AUDIO_USE_GATE,
                gate_init=RAW_AUDIO_GATE_INIT,
            )
            model.audio_residual_head.to(model.device)
        elif FACE_AUDIO_LATE_FUSION_ENABLED:
            if face_validation_dim is None:
                raise RuntimeError(
                    "face_dim is missing for face-audio late fusion"
                )
            model.face_audio_late_fusion_head = (
                FaceValidatedAudioLateFusionHead(
                    audio_dim=raw_audio_dim,
                    face_dim=face_validation_dim,
                    num_classes=len(EMOTIONS),
                    bottleneck_dim=FACE_AUDIO_LATE_BOTTLENECK_DIM,
                    gate_hidden_dim=FACE_AUDIO_LATE_GATE_HIDDEN_DIM,
                    gate_init=FACE_AUDIO_LATE_GATE_INIT,
                )
            )
            model.face_audio_late_fusion_head.to(model.device)
        elif PROMPT_RESIDUAL_ENABLED:
            projector_class = (
                VisionAnchoredEvidenceRouter
                if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
                else DescriptionConditionedAudioResidualProjector
            )
            projector_kwargs = {
                "audio_dim": raw_audio_dim,
                "hidden_size": int(model.config.hidden_size),
                "bottleneck_dim": PROMPT_RESIDUAL_BOTTLENECK_DIM,
                "gate_init": (
                    FACE_VALIDATION_GATE_INIT
                    if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
                    else PROMPT_RESIDUAL_GATE_INIT
                ),
            }
            if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED:
                projector_kwargs["missing_face_gate"] = (
                    FACE_VALIDATION_MISSING_GATE
                )
                projector_kwargs["face_dim"] = face_validation_dim
            model.audio_prompt_residual_projector = projector_class(
                **projector_kwargs
            )
            model.audio_prompt_residual_projector.to(model.device)
        else:
            model.audio_projector = AudioPrefixProjector(
                audio_dim=raw_audio_dim,
                hidden_size=int(model.config.hidden_size),
                num_audio_tokens=RAW_AUDIO_TOKENS,
                bottleneck_dim=RAW_AUDIO_BOTTLENECK_DIM,
                use_gate=RAW_AUDIO_USE_GATE,
                gate_init=RAW_AUDIO_GATE_INIT,
            )
            model.audio_projector.to(model.device)
            if RAW_AUDIO_AUX_WEIGHT > 0:
                model.audio_emotion_head = nn.Linear(
                    int(model.config.hidden_size),
                    len(EMOTIONS),
                )
                model.audio_emotion_head.to(model.device)
    if not use_bf16:
        normalize_trainable_parameter_dtype(model)
    model.print_trainable_parameters()
    trainable, total = count_trainable_parameters(model)
    trainable_pct = 100 * trainable / total if total else 0.0
    print(
        f"All trainable parameters including extra modules: "
        f"{trainable:,} / {total:,} ({trainable_pct:.4f}%)"
    )

    training_args = SFTConfig(
        ddp_find_unused_parameters=True,
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=GRAD_ACC_STEPS,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        metric_for_best_model="loss",
        greater_is_better=False,
        load_best_model_at_end=True,
        optim="paged_adamw_32bit",
        fp16=not use_bf16,
        bf16=use_bf16,
        disable_tqdm=False,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to="none",
        seed=int(os.environ.get("VAER_TRAIN_SEED", "42")),
        data_seed=int(os.environ.get("VAER_TRAIN_SEED", "42")),
        remove_unused_columns=False,
        label_smoothing_factor=0.1,
        max_length=1024,
        loss_type="nll",
    )

    collator = CollatorWithCLIP(tokenizer=tokenizer)

    print("Starting FACS-CLIP alignment training...")
    trainer = FACSAlignTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        processing_class=tokenizer,
        args=training_args,
        data_collator=collator,
        align_weight=0.05,
        align_temperature=0.07,
        clip_align_enabled=clip_align_enabled,
        raw_audio_enabled=raw_audio_is_enabled,
        residual_fusion_enabled=RESIDUAL_FUSION_ENABLED,
        residual_fusion_loss_weight=RESIDUAL_FUSION_LOSS_WEIGHT,
        residual_class_weights=residual_class_weights,
        prompt_residual_enabled=PROMPT_RESIDUAL_ENABLED,
        prompt_residual_coverage_weight=PROMPT_RESIDUAL_COVERAGE_WEIGHT,
        prompt_residual_delta_weight=PROMPT_RESIDUAL_DELTA_WEIGHT,
        face_validated_prompt_residual=(
            FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
        ),
        face_validation_sparsity_weight=(
            FACE_VALIDATION_SPARSITY_WEIGHT
        ),
        face_audio_late_fusion_enabled=FACE_AUDIO_LATE_FUSION_ENABLED,
        face_audio_late_fusion_scale=FACE_AUDIO_LATE_FUSION_SCALE,
        face_audio_late_audio_weight=FACE_AUDIO_LATE_AUDIO_WEIGHT,
        face_audio_late_face_weight=FACE_AUDIO_LATE_FACE_WEIGHT,
        face_audio_late_gate_weight=FACE_AUDIO_LATE_GATE_WEIGHT,
        face_audio_late_delta_weight=FACE_AUDIO_LATE_DELTA_WEIGHT,
        face_audio_late_warmup_ratio=FACE_AUDIO_LATE_WARMUP_RATIO,
        raw_audio_aux_weight=RAW_AUDIO_AUX_WEIGHT,
        raw_audio_scl_weight=RAW_AUDIO_SCL_WEIGHT,
        raw_audio_scl_temperature=RAW_AUDIO_SCL_TEMP,
    )

    trainer.train()

    if not trainer.is_world_process_zero():
        return

    print(f"Saving weights to {OUTPUT_DIR}")
    trained_model = unwrap_parallel_model(trainer.model)
    trained_model.save_pretrained(OUTPUT_DIR)
    save_backbone_manifest(OUTPUT_DIR, MODEL_ID, tokenizer)
    if raw_audio_is_enabled:
        raw_audio_payload = {
            "base_model_id": MODEL_ID,
            "residual_mode": RESIDUAL_FUSION_ENABLED,
            "prompt_residual_mode": PROMPT_RESIDUAL_ENABLED,
            "face_validated_prompt_residual": (
                FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
            ),
            "face_audio_late_fusion_mode": FACE_AUDIO_LATE_FUSION_ENABLED,
            "late_fusion_version": (
                3 if FACE_AUDIO_LATE_FUSION_ENABLED
                else 2 if RESIDUAL_FUSION_ENABLED
                else None
            ),
            "late_fusion_policy": (
                "classwise_audio_face_evidence"
                if FACE_AUDIO_LATE_FUSION_ENABLED
                else "confidence_gated_product_of_experts"
                if RESIDUAL_FUSION_ENABLED
                else None
            ),
            "audio_dim": raw_audio_dim,
            "hidden_size": int(model.config.hidden_size),
            "num_audio_tokens": RAW_AUDIO_TOKENS,
            "bottleneck_dim": (
                RESIDUAL_FUSION_BOTTLENECK_DIM if RESIDUAL_FUSION_ENABLED else RAW_AUDIO_BOTTLENECK_DIM
            ),
            "use_gate": RAW_AUDIO_USE_GATE,
            "gate_init": RAW_AUDIO_GATE_INIT,
            "residual_alpha": RESIDUAL_FUSION_ALPHA,
            "residual_loss_weight": RESIDUAL_FUSION_LOSS_WEIGHT,
            "residual_class_balanced": RESIDUAL_CLASS_BALANCED,
            "residual_class_weight_power": RESIDUAL_CLASS_WEIGHT_POWER,
            "residual_class_weight_max": RESIDUAL_CLASS_WEIGHT_MAX,
            "warm_start_adapter": WARM_START_ADAPTER,
            "freeze_warm_start_lora": FREEZE_WARM_START_LORA,
            "train_audio_only": TRAIN_AUDIO_ONLY,
            "context_turns": CONTEXT_TURNS,
            "train_face_json": TRAIN_FACE_JSON,
            "train_audio_json": TRAIN_AUDIO_JSON,
            "dev_face_json": DEV_FACE_JSON,
            "dev_audio_json": DEV_AUDIO_JSON,
            "emotions": EMOTIONS,
            "train_embedding_path": TRAIN_RAW_AUDIO_EMB_PATH,
            "dev_embedding_path": DEV_RAW_AUDIO_EMB_PATH,
            "train_face_embedding_path": (
                TRAIN_FACE_EMB_PATH
                if (
                    FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
                    or FACE_AUDIO_LATE_FUSION_ENABLED
                )
                else None
            ),
            "dev_face_embedding_path": (
                DEV_FACE_EMB_PATH
                if (
                    FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
                    or FACE_AUDIO_LATE_FUSION_ENABLED
                )
                else None
            ),
        }
        if FACE_AUDIO_LATE_FUSION_ENABLED:
            raw_audio_payload.update(
                {
                    "face_dim": face_validation_dim,
                    "bottleneck_dim": FACE_AUDIO_LATE_BOTTLENECK_DIM,
                    "gate_hidden_dim": FACE_AUDIO_LATE_GATE_HIDDEN_DIM,
                    "gate_init": FACE_AUDIO_LATE_GATE_INIT,
                    "fusion_scale": FACE_AUDIO_LATE_FUSION_SCALE,
                    "audio_loss_weight": FACE_AUDIO_LATE_AUDIO_WEIGHT,
                    "face_loss_weight": FACE_AUDIO_LATE_FACE_WEIGHT,
                    "gate_loss_weight": FACE_AUDIO_LATE_GATE_WEIGHT,
                    "delta_loss_weight": FACE_AUDIO_LATE_DELTA_WEIGHT,
                    "gate_warmup_ratio": FACE_AUDIO_LATE_WARMUP_RATIO,
                    "fusion_location": "post_qwen_class_logits",
                    "gate_type": "classwise_audio_face_evidence",
                    "gate_objective": (
                        "helpfulness_bce_with_shuffled_face_negatives"
                    ),
                    "train_face_embedding_path": TRAIN_FACE_EMB_PATH,
                    "dev_face_embedding_path": DEV_FACE_EMB_PATH,
                    "face_audio_late_fusion_head": (
                        trained_model.face_audio_late_fusion_head.state_dict()
                    ),
                }
            )
        elif RESIDUAL_FUSION_ENABLED:
            raw_audio_payload["audio_residual_head"] = trained_model.audio_residual_head.state_dict()
        elif PROMPT_RESIDUAL_ENABLED:
            raw_audio_payload.update(
                {
                    "bottleneck_dim": PROMPT_RESIDUAL_BOTTLENECK_DIM,
                    "gate_init": PROMPT_RESIDUAL_GATE_INIT,
                    "face_validation_gate_init": FACE_VALIDATION_GATE_INIT,
                    "face_validation_missing_gate": (
                        FACE_VALIDATION_MISSING_GATE
                    ),
                    "face_validation_sparsity_weight": (
                        FACE_VALIDATION_SPARSITY_WEIGHT
                    ),
                    "face_dim": face_validation_dim,
                    "anchor_modality": getattr(trained_model.audio_prompt_residual_projector, "anchor_modality", "visual"),
                    "contrast_modality": getattr(trained_model.audio_prompt_residual_projector, "contrast_modality", "visual"),
                    "vision_anchored_evidence_routing": (
                        FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
                    ),
                    "evidence_router": (
                        "visual_text_audio_span_routing"
                        if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
                        else "none"
                    ),
                    "coverage_loss_weight": PROMPT_RESIDUAL_COVERAGE_WEIGHT,
                    "delta_loss_weight": PROMPT_RESIDUAL_DELTA_WEIGHT,
                    "fusion_location": (
                        "vision_text_audio_prompt_span_additive"
                        if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
                        else "vocal_tone_embedding_additive"
                    ),
                    "allow_missing_face_cues": (
                        PROMPT_RESIDUAL_ALLOW_MISSING_FACE_CUES
                    ),
                    "audio_prompt_residual_projector": (
                        trained_model.audio_prompt_residual_projector.state_dict()
                    ),
                }
            )
        else:
            raw_audio_payload["audio_projector"] = trained_model.audio_projector.state_dict()
            raw_audio_payload["audio_emotion_head"] = (
                trained_model.audio_emotion_head.state_dict()
                if hasattr(trained_model, "audio_emotion_head")
                else None
            )
        torch.save(raw_audio_payload, os.path.join(OUTPUT_DIR, RAW_AUDIO_MODULES_NAME))
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("All done!")


if __name__ == "__main__":
    main()
