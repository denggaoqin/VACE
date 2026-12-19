from common.distributed_training import connect_auxiliary_parameters
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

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
from trl import SFTConfig, SFTTrainer
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from common.model_loading import load_causal_lm, resolve_training_device_map
from common.backbones import evidence_marker_ids, base_model, is_legacy_qwen, training_text, configure_tokenizer, mask_native_labels, require_runtime, save_backbone_manifest
from common.backbone_embeddings import tag_embeddings
from common.modality_control import router_inputs, injection_kwargs, checkpoint_modalities, current_utterance_marker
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
from VACE_MELD.project_paths import (
    ADAPTERS_ROOT,
    AUDIO_EMBEDDINGS_ROOT,
    HF_CACHE,
    resolve_adapter,
    variant_name,
)

import os
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)



PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUNDLED_IEMOCAP_ASSETS = os.path.join(PROJECT_ROOT, "assets", "iemocap")
IEMOCAP_ASSET_ROOT = os.environ.get("IEMOCAP_ASSET_ROOT", PROJECT_ROOT)
MODEL_ID     = base_model("iemocap")
CLASS_MODE   = 6
TEST_SESSION = "Ses05"
RAW_AUDIO_ENV = "IEMOCAP_ENABLE_RAW_AUDIO"
RAW_AUDIO_RESIDUAL_ENV = "IEMOCAP_RAW_AUDIO_RESIDUAL_FUSION"
RAW_AUDIO_PROMPT_RESIDUAL_ENV = "IEMOCAP_RAW_AUDIO_PROMPT_RESIDUAL"
FACE_VALIDATED_PROMPT_RESIDUAL_ENV = "IEMOCAP_FACE_VALIDATED_PROMPT_RESIDUAL"
FACE_AUDIO_LATE_FUSION_ENV = "IEMOCAP_FACE_AUDIO_LATE_FUSION"
RAW_AUDIO_MODULES_NAME = "raw_audio_modules.pt"
WARM_START_ADAPTER = os.environ.get("IEMOCAP_WARM_START_ADAPTER", "").strip()
FREEZE_WARM_START_LORA = parse_bool_env(
    os.environ.get("IEMOCAP_FREEZE_WARM_START_LORA"),
    default=True,
)
TRAIN_AUDIO_ONLY = parse_bool_env(
    os.environ.get("IEMOCAP_TRAIN_AUDIO_ONLY"),
    default=bool(WARM_START_ADAPTER),
)
RAW_AUDIO_TOKENS = int(os.environ.get("IEMOCAP_RAW_AUDIO_TOKENS", "4"))
RAW_AUDIO_BOTTLENECK_DIM = int(os.environ.get("IEMOCAP_RAW_AUDIO_BOTTLENECK_DIM", "512"))
RAW_AUDIO_USE_GATE = parse_bool_env(os.environ.get("IEMOCAP_RAW_AUDIO_USE_GATE"), default=False)
RAW_AUDIO_GATE_INIT = float(os.environ.get("IEMOCAP_RAW_AUDIO_GATE_INIT", "0.05"))
RAW_AUDIO_AUX_WEIGHT = float(os.environ.get("IEMOCAP_RAW_AUDIO_AUX_WEIGHT", "0.0"))
RAW_AUDIO_SCL_WEIGHT = float(os.environ.get("IEMOCAP_RAW_AUDIO_SCL_WEIGHT", "0.0"))
RAW_AUDIO_SCL_TEMP = float(os.environ.get("IEMOCAP_RAW_AUDIO_SCL_TEMP", "0.07"))
RESIDUAL_FUSION_ENABLED = parse_bool_env(os.environ.get(RAW_AUDIO_RESIDUAL_ENV), default=False)
RESIDUAL_FUSION_ALPHA = float(os.environ.get("IEMOCAP_RAW_AUDIO_RESIDUAL_ALPHA", "0.05"))
RESIDUAL_FUSION_LOSS_WEIGHT = float(os.environ.get("IEMOCAP_RAW_AUDIO_RESIDUAL_LOSS_WEIGHT", "1.0"))
RESIDUAL_FUSION_BOTTLENECK_DIM = int(
    os.environ.get("IEMOCAP_RAW_AUDIO_RESIDUAL_BOTTLENECK_DIM", "256")
)
PROMPT_RESIDUAL_ENABLED = parse_bool_env(
    os.environ.get(RAW_AUDIO_PROMPT_RESIDUAL_ENV),
    default=False,
)
PROMPT_RESIDUAL_COVERAGE_WEIGHT = float(
    os.environ.get("IEMOCAP_RAW_AUDIO_COVERAGE_LOSS_WEIGHT", "0.10")
)
PROMPT_RESIDUAL_DELTA_WEIGHT = float(
    os.environ.get("IEMOCAP_RAW_AUDIO_DELTA_LOSS_WEIGHT", "0.001")
)
PROMPT_RESIDUAL_BOTTLENECK_DIM = int(
    os.environ.get("IEMOCAP_RAW_AUDIO_PROMPT_BOTTLENECK_DIM", "256")
)
PROMPT_RESIDUAL_GATE_INIT = float(
    os.environ.get("IEMOCAP_RAW_AUDIO_PROMPT_GATE_INIT", "0.02")
)
FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED = parse_bool_env(
    os.environ.get(FACE_VALIDATED_PROMPT_RESIDUAL_ENV),
    default=False,
)
FACE_VALIDATION_GATE_INIT = float(
    os.environ.get("IEMOCAP_FACE_VALIDATION_GATE_INIT", "0.02")
)
FACE_VALIDATION_MISSING_GATE = float(
    os.environ.get("IEMOCAP_FACE_VALIDATION_MISSING_GATE", "0.0")
)
FACE_VALIDATION_SPARSITY_WEIGHT = float(
    os.environ.get("IEMOCAP_FACE_VALIDATION_SPARSITY_WEIGHT", "0.0")
)
FACE_VALIDATION_TARGET_MEAN = float(
    os.environ.get("IEMOCAP_FACE_GATE_TARGET_MEAN", "0.03")
)
FACE_VALIDATION_TARGET_WEIGHT = float(
    os.environ.get("IEMOCAP_FACE_GATE_TARGET_WEIGHT", "0.10")
)
FACE_VALIDATION_RANKING_WEIGHT = float(
    os.environ.get("IEMOCAP_FACE_GATE_RANKING_WEIGHT", "0.10")
)
FACE_VALIDATION_RANKING_MARGIN = float(
    os.environ.get("IEMOCAP_FACE_GATE_RANKING_MARGIN", "0.50")
)
FACE_VALIDATION_WARMUP_RATIO = float(
    os.environ.get("IEMOCAP_FACE_GATE_WARMUP_RATIO", "0.10")
)
FACE_VALIDATION_USE_COSINE = parse_bool_env(
    os.environ.get("IEMOCAP_FACE_GATE_USE_COSINE"),
    default=True,
)
FACE_AUDIO_LATE_FUSION_ENABLED = parse_bool_env(
    os.environ.get(FACE_AUDIO_LATE_FUSION_ENV),
    default=False,
)
FACE_AUDIO_LATE_BOTTLENECK_DIM = int(
    os.environ.get("IEMOCAP_FACE_AUDIO_LATE_BOTTLENECK_DIM", "256")
)
FACE_AUDIO_LATE_GATE_HIDDEN_DIM = int(
    os.environ.get("IEMOCAP_FACE_AUDIO_LATE_GATE_HIDDEN_DIM", "64")
)
FACE_AUDIO_LATE_GATE_INIT = float(
    os.environ.get("IEMOCAP_FACE_AUDIO_LATE_GATE_INIT", "0.05")
)
FACE_AUDIO_LATE_FUSION_SCALE = float(
    os.environ.get("IEMOCAP_FACE_AUDIO_LATE_FUSION_SCALE", "1.0")
)
FACE_AUDIO_LATE_AUDIO_WEIGHT = float(
    os.environ.get("IEMOCAP_FACE_AUDIO_LATE_AUDIO_WEIGHT", "0.10")
)
FACE_AUDIO_LATE_FACE_WEIGHT = float(
    os.environ.get("IEMOCAP_FACE_AUDIO_LATE_FACE_WEIGHT", "0.05")
)
FACE_AUDIO_LATE_GATE_WEIGHT = float(
    os.environ.get("IEMOCAP_FACE_AUDIO_LATE_GATE_WEIGHT", "0.10")
)
FACE_AUDIO_LATE_DELTA_WEIGHT = float(
    os.environ.get("IEMOCAP_FACE_AUDIO_LATE_DELTA_WEIGHT", "0.001")
)
FACE_AUDIO_LATE_WARMUP_RATIO = float(
    os.environ.get("IEMOCAP_FACE_AUDIO_LATE_WARMUP_RATIO", "0.20")
)
PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE = float(
    os.environ.get("IEMOCAP_PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE", "0.90")
)

def default_output_dir() -> str:
    base_name = f"iemocap_scl_{CLASS_MODE}class_{TEST_SESSION}"
    if parse_bool_env(os.environ.get(RAW_AUDIO_ENV), default=False):
        base_name += "_raw_audio"
        if PROMPT_RESIDUAL_ENABLED:
            base_name += "_prompt_residual"
            if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED:
                base_name += "_face_validated"
        elif FACE_AUDIO_LATE_FUSION_ENABLED:
            base_name += "_face_audio_late_fusion"
        elif RESIDUAL_FUSION_ENABLED:
            base_name += "_residual"
        if RAW_AUDIO_USE_GATE:
            base_name += "_gated"
        if WARM_START_ADAPTER:
            base_name += "_warm_audio_only"
    return str(ADAPTERS_ROOT / variant_name(base_name))


OUTPUT_DIR   = os.environ.get("IEMOCAP_OUTPUT_DIR", default_output_dir())

TIMELINE_CSV   = os.environ.get("IEMOCAP_TIMELINE_CSV", os.path.join(BUNDLED_IEMOCAP_ASSETS, "iemocap_full_timeline.csv"))
FACE_JSON      = os.environ.get("IEMOCAP_TRAIN_FACE_JSON", os.path.join(BUNDLED_IEMOCAP_ASSETS, "fold5_train_face.json"))
AUDIO_JSON     = os.environ.get("IEMOCAP_TRAIN_AUDIO_JSON", os.path.join(BUNDLED_IEMOCAP_ASSETS, "fold5_train_audio.json"))
CLIP_EMB_PATH  = os.environ.get("IEMOCAP_CLIP_EMB_PATH", os.path.join(IEMOCAP_ASSET_ROOT, "face_clip_embeddings_iemocap.pt"))
FACE_EMBEDDINGS_ROOT = os.path.join(PROJECT_ROOT, "artifacts", "face_embeddings")
TRAIN_FACE_EMB_PATH = os.environ.get(
    "IEMOCAP_TRAIN_FACE_EMB_PATH",
    os.path.join(FACE_EMBEDDINGS_ROOT, "iemocap_train_visual_342.pt"),
)
OPENSMILE_TRAIN_AUDIO_EMB_PATH = (
    AUDIO_EMBEDDINGS_ROOT / "iemocap_train_opensmile_1582.pt"
)
WAVLM_TRAIN_AUDIO_EMB_PATH = (
    AUDIO_EMBEDDINGS_ROOT
    / "iemocap_train_microsoft_wavlm_base_plus_late4.pt"
)
DEFAULT_TRAIN_AUDIO_EMB_PATH = (
    OPENSMILE_TRAIN_AUDIO_EMB_PATH
    if OPENSMILE_TRAIN_AUDIO_EMB_PATH.exists()
    else WAVLM_TRAIN_AUDIO_EMB_PATH
)
DEFAULT_TEST_AUDIO_EMB_PATH = AUDIO_EMBEDDINGS_ROOT / "iemocap_test_microsoft_wavlm_base_plus_late4.pt"
TRAIN_RAW_AUDIO_EMB_PATH = os.environ.get(
    "IEMOCAP_TRAIN_RAW_AUDIO_EMB_PATH",
    str(DEFAULT_TRAIN_AUDIO_EMB_PATH),
)
TEST_RAW_AUDIO_EMB_PATH = os.environ.get(
    "IEMOCAP_TEST_RAW_AUDIO_EMB_PATH",
    str(DEFAULT_TEST_AUDIO_EMB_PATH),
)

BATCH_SIZE     = int(os.environ.get("IEMOCAP_TRAIN_BATCH_SIZE", "1"))
GRAD_ACC_STEPS = int(os.environ.get("IEMOCAP_GRAD_ACC_STEPS", "16"))
EPOCHS         = float(os.environ.get("IEMOCAP_TRAIN_EPOCHS", "1"))
LR             = float(os.environ.get("IEMOCAP_LEARNING_RATE", "2e-4"))
ALIGN_WEIGHT   = 0.05
ALIGN_TEMP     = 0.07
CLIP_ALIGN_ENV = "NEWWORK_ENABLE_CLIP_ALIGN"


def clip_alignment_enabled() -> bool:
    value = os.environ.get(CLIP_ALIGN_ENV, "0").strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"{CLIP_ALIGN_ENV} must be 1/0, true/false, yes/no, or on/off")


def raw_audio_enabled() -> bool:
    return parse_bool_env(os.environ.get(RAW_AUDIO_ENV), default=False)


def residual_fusion_enabled() -> bool:
    return parse_bool_env(os.environ.get(RAW_AUDIO_RESIDUAL_ENV), default=False)


def use_bf16_training() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def normalize_trainable_parameter_dtype(model, dtype=torch.float32):
    for param in model.parameters():
        if param.requires_grad and param.dtype != dtype:
            param.data = param.data.to(dtype)


def freeze_model_parameters(model):
    for param in model.parameters():
        param.requires_grad = False


def unwrap_parallel_model(model):
    while hasattr(model, "module"):
        model = model.module
    return model

EMO_MAPPING = {
    4: {'neu': 'neutral', 'hap': 'joy', 'exc': 'joy',     'sad': 'sadness', 'ang': 'anger'},
    6: {'neu': 'neutral', 'hap': 'joy', 'exc': 'excited', 'sad': 'sadness', 'ang': 'anger', 'fru': 'frustrated'}
}
VALID_EMOTIONS = sorted(set(EMO_MAPPING[CLASS_MODE].values()))


def load_normalized_json(json_path):
    if not os.path.exists(json_path):
        return {}
    with open(json_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    normalized = {}
    for k, v in raw_data.items():
        clean_key = os.path.basename(k).split('.')[0]
        desc = str(v.get("description", "") or v.get("text", "") or v) if isinstance(v, dict) else str(v)
        normalized[clean_key] = desc
    return normalized



def build_iemocap_dataset(
    timeline_csv,
    face_json,
    audio_json,
    clip_emb_path,
    raw_audio_embeddings=None,
    raw_audio_dim=None,
    face_embeddings=None,
    face_dim=None,
    split='train',
):
    df = pd.read_csv(timeline_csv)
    df = df.reset_index(drop=True)
    current_map   = EMO_MAPPING[CLASS_MODE]
    valid_emo_str = ", ".join(VALID_EMOTIONS)

    face_descs  = load_normalized_json(face_json)
    audio_descs = load_normalized_json(audio_json)

    clip_embeddings = {}
    if clip_emb_path and os.path.exists(clip_emb_path):
        clip_embeddings = torch.load(clip_emb_path, weights_only=True)
        print(f"Loaded CLIP embeddings: {len(clip_embeddings)}")

    HISTORY_WINDOW = int(os.environ.get("IEMOCAP_CONTEXT_TURNS", "3"))
    if HISTORY_WINDOW < 0:
        raise ValueError("IEMOCAP_CONTEXT_TURNS must be nonnegative")
    dataset_list   = []

    for i, row in df.iterrows():
        utt_id     = row['ID']
        session_id = str(utt_id)[:5]
        raw_emo    = str(row['Emotion']).lower()

        if split == 'train' and session_id not in {'Ses01', 'Ses02', 'Ses03'}:
            continue
        if raw_emo not in current_map:
            continue

        target_emotion = current_map[raw_emo]
        emotion_id = VALID_EMOTIONS.index(target_emotion)
        curr_prefix    = "_".join(utt_id.split('_')[:-1])
        curr_speaker   = utt_id.split('_')[-1][0]
        raw_text       = str(row.get('Utterance', ""))

        dialogue_history = [
            f"Speaker {df.iloc[j]['ID'].split('_')[-1][0]}: \"{str(df.iloc[j].get('Utterance', ''))}\""
            for j in range(max(0, i - HISTORY_WINDOW), i)
            if "_".join(df.iloc[j]['ID'].split('_')[:-1]) == curr_prefix
        ]
        context_text = "\n".join(dialogue_history) if dialogue_history else "Start of interaction."
        current_text = f"[Speaker {curr_speaker}]: {raw_text}"

        face_desc  = face_descs.get(utt_id, "neutral expression")
        audio_desc = audio_descs.get(utt_id, "normal speech volume")
        instruction = (
            "You are an expert in psychology and multimodal emotion recognition. "
            "Analyze the following multi-modal clues to determine the speaker's emotion.\n\n"
            f"[Context]:\n{context_text}\n\n"
            f"[Current Utterance]:\n{current_text}\n\n"
            f"[Facial Expression]: {face_desc}\n"
            f"[Vocal Tone]: {audio_desc}\n\n"
            f"Output exactly one of the following emotions: {valid_emo_str}."
        )

        direct_face_emb = None
        if face_dim is not None:
            direct_face_emb = (
                face_embeddings.get(utt_id)
                if face_embeddings is not None
                else None
            )
            has_face_evidence = direct_face_emb is not None
        else:
            has_face_evidence = bool(
                utt_id in face_descs and face_desc.strip()
            )
        has_real_face = bool(face_desc and face_desc != "neutral expression"
                             and face_desc != "No facial movement detected.")
        clip_emb = clip_embeddings.get(utt_id, torch.zeros(512)) if has_real_face else torch.zeros(512)
        raw_audio_emb = None
        if raw_audio_dim is not None:
            raw_audio_emb = (
                raw_audio_embeddings.get(utt_id)
                if raw_audio_embeddings is not None
                else None
            )

        sample = {
            "prompt":        instruction,
            "response":      target_emotion,
            "emotion":       target_emotion,
            "emotion_id":    emotion_id,
            "clip_emb":      clip_emb.tolist(),
            "face_desc":     face_desc,
            "audio_desc":    audio_desc,
            "has_real_face": has_real_face,
            "has_face_evidence": has_face_evidence,
        }
        if raw_audio_dim is not None:
            sample["has_raw_audio"] = raw_audio_emb is not None
            if raw_audio_emb is None:
                raw_audio_emb = torch.zeros(raw_audio_dim)
            sample["raw_audio_emb"] = raw_audio_emb.tolist()
        if face_dim is not None:
            if direct_face_emb is None:
                direct_face_emb = torch.zeros(face_dim)
            sample["face_emb"] = direct_face_emb.tolist()

        dataset_list.append(sample)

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
    def __init__(self, hidden_size=3584, clip_dim=512):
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
        
        self.response_template_ids = self.tokenizer.encode(
            "<|im_start|>assistant\n", add_special_tokens=False
        )

    def __call__(self, examples):
        input_ids = [
            e["input_ids"].tolist() if isinstance(e["input_ids"], torch.Tensor)
            else list(e["input_ids"])
            for e in examples
        ]

        padded = self.tokenizer.pad(
            {"input_ids": input_ids},
            padding=True,
            return_tensors="pt",
        )

        labels = padded["input_ids"].clone()
        tmpl   = self.response_template_ids
        tmpl_len = len(tmpl)

        for i in range(len(input_ids)):
            seq   = padded["input_ids"][i].tolist()
            found = False
            for pos in range(len(seq) - tmpl_len + 1):
                if seq[pos:pos + tmpl_len] == tmpl:
                    labels[i, :pos + tmpl_len] = -100
                    found = True
                    break
            if not found:
                labels[i, :] = -100

        if not is_legacy_qwen(MODEL_ID):
            labels = mask_native_labels(self.tokenizer, padded["input_ids"], padded["attention_mask"])

        batch = {
            "input_ids":      padded["input_ids"],
            "attention_mask": padded["attention_mask"],
            "labels":         labels,
        }

        if "clip_emb" in examples[0]:
            clip_vals = [
                torch.tensor(e["clip_emb"]) if isinstance(e["clip_emb"], list)
                else e["clip_emb"]
                for e in examples
            ]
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
        if "has_raw_audio" in examples[0]:
            batch["has_raw_audio"] = [bool(e["has_raw_audio"]) for e in examples]
        if "emotion_id" in examples[0]:
            batch["emotion_id"] = torch.tensor(
                [int(e["emotion_id"]) for e in examples],
                dtype=torch.long,
            )
        if "face_emb" in examples[0]:
            face_vals = []
            for e in examples:
                value = e["face_emb"]
                if isinstance(value, list):
                    face_vals.append(
                        torch.tensor(value, dtype=torch.float32)
                    )
                else:
                    face_vals.append(value.float())
            batch["face_emb"] = torch.stack(face_vals)

        return batch


class SCLTrainer(SFTTrainer):
    def __init__(
        self,
        *args,
        align_weight=0.1,
        align_temperature=0.07,
        clip_align_enabled=False,
        raw_audio_enabled=False,
        residual_fusion_enabled=False,
        residual_fusion_loss_weight=1.0,
        prompt_residual_enabled=False,
        prompt_residual_coverage_weight=0.1,
        prompt_residual_delta_weight=0.001,
        face_validated_prompt_residual=False,
        face_validation_sparsity_weight=0.01,
        face_validation_target_mean=0.03,
        face_validation_target_weight=0.1,
        face_validation_ranking_weight=0.1,
        face_validation_ranking_margin=0.02,
        face_validation_warmup_ratio=0.1,
        face_audio_late_fusion_enabled=False,
        face_audio_late_fusion_scale=1.0,
        face_audio_late_audio_weight=0.1,
        face_audio_late_face_weight=0.05,
        face_audio_late_gate_weight=0.1,
        face_audio_late_delta_weight=0.001,
        face_audio_late_warmup_ratio=0.2,
        raw_audio_aux_weight=0.0,
        raw_audio_scl_weight=0.0,
        raw_audio_scl_temperature=0.07,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.align_weight      = align_weight
        self.align_temperature = align_temperature
        self.clip_align_enabled = clip_align_enabled and align_weight > 0
        self.raw_audio_enabled = raw_audio_enabled
        self.residual_fusion_enabled = residual_fusion_enabled and raw_audio_enabled
        self.prompt_residual_enabled = prompt_residual_enabled and raw_audio_enabled
        self.raw_audio_residual_loss_weight = float(residual_fusion_loss_weight)
        self.prompt_residual_coverage_weight = float(
            prompt_residual_coverage_weight
        )
        self.prompt_residual_delta_weight = float(prompt_residual_delta_weight)
        self.face_validated_prompt_residual = (
            bool(face_validated_prompt_residual)
            and self.prompt_residual_enabled
        )
        self.face_validation_sparsity_weight = float(
            face_validation_sparsity_weight
        )
        self.face_validation_target_mean = float(
            face_validation_target_mean
        )
        self.face_validation_target_weight = float(
            face_validation_target_weight
        )
        self.face_validation_ranking_weight = float(
            face_validation_ranking_weight
        )
        self.face_validation_ranking_margin = float(
            face_validation_ranking_margin
        )
        self.face_validation_warmup_ratio = float(
            face_validation_warmup_ratio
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
            raise RuntimeError("model without projector attribute. Please ensure the model has a FACSToCLIPProjector instance as 'projector'.")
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

        self.total_ce_loss    = 0.0
        self.total_align_loss = 0.0
        self.total_audio_aux_loss = 0.0
        self.total_audio_scl_loss = 0.0
        self.total_audio_residual_loss = 0.0
        self.total_audio_coverage_loss = 0.0
        self.total_audio_delta_loss = 0.0
        self.total_face_gate_loss = 0.0
        self.total_face_target_loss = 0.0
        self.total_face_ranking_loss = 0.0
        self.total_face_gate_value = 0.0
        self.total_face_negative_gate_value = 0.0
        self.total_face_gate_gap = 0.0
        self.face_ranking_step_count = 0
        self.total_late_fusion_loss = 0.0
        self.total_late_audio_loss = 0.0
        self.total_late_face_loss = 0.0
        self.total_late_gate_loss = 0.0
        self.total_late_gold_gate = 0.0
        self.total_late_negative_gate = 0.0
        self.total_late_help_target = 0.0
        self.cur_step_count   = 0
        self.vocal_tone_marker_ids = evidence_marker_ids(self._tokenizer,
            "[Vocal Tone]:",
            add_special_tokens=False,
        )
        self.facial_expression_marker_ids = evidence_marker_ids(self._tokenizer,
            "[Facial Expression]:",
            add_special_tokens=False,
        )
        self.current_utterance_marker_ids = evidence_marker_ids(self._tokenizer,
            current_utterance_marker(os.environ.get('VAER_ANCHOR_MODALITY', 'visual')) if is_legacy_qwen(MODEL_ID) else '[Current Utterance]:\n',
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
        for emotion in VALID_EMOTIONS:
            token_ids = self._tokenizer.encode(
                emotion,
                add_special_tokens=False,
            )
            if not token_ids:
                raise ValueError(f"Could not tokenize emotion label: {emotion}")
            self.label_first_token_ids.append(token_ids[0])

    def _build_evidence_spans(
        self,
        input_ids: torch.Tensor,
    ):
        visual_spans = find_optional_bounded_content_spans(
            input_ids,
            self.facial_expression_marker_ids,
            self.vocal_tone_marker_ids,
        )
        audio_spans = [
            span
            for span in find_bounded_content_spans(
                input_ids,
                self.vocal_tone_marker_ids,
                self.output_marker_ids,
            )
        ]
        text_spans = find_optional_bounded_content_spans(
            input_ids,
            self.current_utterance_marker_ids,
            self.facial_expression_marker_ids,
        )
        fallback_text_spans = find_optional_bounded_content_spans(
            input_ids,
            self.current_dialogue_marker_ids,
            self.output_marker_ids,
        )
        text_spans = [
            current_span if current_span is not None else fallback_span
            for current_span, fallback_span in zip(
                text_spans,
                fallback_text_spans,
            )
        ]
        return {
            "visual": visual_spans,
            "text": text_spans,
            "audio": audio_spans,
        }

    def _pool_audio_descriptions(self, model, descriptions):
        if descriptions is None:
            raise RuntimeError(
                "prompt residual mode requires vocal-tone descriptions"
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
        return (
            (description_embeds * mask).sum(dim=1)
            / mask.sum(dim=1).clamp_min(1)
        )

    def _find_face_span(self, input_ids: torch.Tensor, face_desc: str):
     
        if not face_desc or "neutral expression" in face_desc:
            return 0, 0
        desc_ids = self._tokenizer.encode(face_desc, add_special_tokens=False)
        if not desc_ids:
            return 0, 0
        seq = input_ids.tolist()
        for pos in range(len(seq) - len(desc_ids) + 1):
            if seq[pos:pos + len(desc_ids)] == desc_ids:
                return pos, pos + len(desc_ids)
        return 0, 0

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

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        core_model = unwrap_parallel_model(model)
        clip_embs_batch = inputs.pop("clip_emb", None)
        face_descs_batch = inputs.pop("face_desc", None)
        audio_descs_batch = inputs.pop("audio_desc", None)
        has_real_batch = inputs.pop("has_real_face", None)
        has_face_evidence = inputs.pop("has_face_evidence", None)
        raw_audio_embs = inputs.pop("raw_audio_emb", None)
        direct_face_embs = inputs.pop("face_emb", None)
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
        face_target_loss = torch.tensor(
            0.0,
            device=original_input_ids.device,
        )
        face_ranking_loss = torch.tensor(
            0.0,
            device=original_input_ids.device,
        )
        face_negative_gate = None
        face_gate_gap = None
        needs_hidden_states = (
            self.clip_align_enabled
            or self.raw_audio_aux_weight > 0
            or self.raw_audio_scl_weight > 0
        )
        if self.face_audio_late_fusion_enabled:
            if raw_audio_embs is None or direct_face_embs is None:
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
                direct_face_embs.to(late_device),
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
                    direct_face_embs.to(late_device)[negative_indices],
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
                            self.face_audio_late_warmup_ratio * max_steps
                        )
                    ),
                )
                if self.face_audio_late_warmup_ratio > 0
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
                self.total_late_fusion_loss += (
                    0.0
                    if gate_is_warming_up
                    else late_fusion_loss.detach().item()
                )
                self.total_late_audio_loss += late_audio_loss.detach().item()
                self.total_late_face_loss += late_face_loss.detach().item()
                self.total_late_gate_loss += (
                    0.0
                    if gate_is_warming_up
                    else late_gate_loss.detach().item()
                )
                self.total_late_gold_gate += late_gold_gate.detach().item()
                self.total_late_negative_gate += (
                    late_negative_gate.detach().item()
                )
                self.total_late_help_target += (
                    late_help_target.detach().item()
                )
                self.cur_step_count += 1
            return (total_loss, late_outputs) if return_outputs else total_loss

        if self.residual_fusion_enabled:
            if raw_audio_embs is None:
                raise RuntimeError("residual fusion is enabled but raw_audio_emb is missing from the batch")
            head_device = next(core_model.audio_residual_head.parameters()).device
            audio_logits = core_model.audio_residual_head(
                raw_audio_embs.to(head_device)
            )
            if emotion_ids is None:
                raise RuntimeError("residual fusion requires emotion_id labels")
            residual_loss = F.cross_entropy(
                audio_logits,
                emotion_ids.to(audio_logits.device),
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
                if face_descs_batch is None:
                    raise RuntimeError(
                        "face-validated prompt residual requires face descriptions"
                    )
                face_emb = self._pool_audio_descriptions(
                    core_model,
                    face_descs_batch,
                )
                max_steps = max(int(getattr(self.state, "max_steps", 0)), 1)
                gate_warmup_steps = (
                    max(
                        1,
                        int(
                            round(
                                self.face_validation_warmup_ratio
                                * max_steps
                            )
                        ),
                    )
                    if self.face_validation_warmup_ratio > 0
                    else 0
                )
                gate_is_warming_up = (
                    model.training
                    and self.state.global_step < gate_warmup_steps
                )
                if isinstance(projector, VisionAnchoredEvidenceRouter):
                    routed_evidence = projector(
                        raw_audio_embs.to(projector_device),
                        description_emb.to(projector_device),
                        face_emb.to(projector_device),
                        has_face=has_face_evidence,
                        **router_inputs(projector, core_model, inputs["input_ids"], self._build_evidence_spans(inputs["input_ids"]), has_raw_audio),
                        detach_gate=gate_is_warming_up,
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
                        detach_gate=gate_is_warming_up,
                    )
                has_face_tensor = torch.as_tensor(
                    (
                        has_face_evidence
                        if has_face_evidence is not None
                        else [True] * face_gate.shape[0]
                    ),
                    dtype=torch.bool,
                    device=face_gate.device,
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
                if routed_evidence is None or projector.anchor_modality == "visual":
                    valid_gate = valid_gate & has_face_tensor
                if valid_gate.any() and not gate_is_warming_up:
                    valid_positive_gates = face_gate[valid_gate]
                    face_gate_loss = valid_positive_gates.mean().to(
                        original_input_ids.device
                    )
                    target_gates = torch.full_like(
                        valid_positive_gates,
                        self.face_validation_target_mean,
                    )
                    face_target_loss = F.binary_cross_entropy(
                        valid_positive_gates,
                        target_gates,
                    ).to(
                        original_input_ids.device
                    )
                    if (
                        self.face_validation_ranking_weight > 0
                        and emotion_ids is not None
                        and int(valid_gate.sum().item()) > 1
                    ):
                        labels = emotion_ids.to(face_gate.device)
                        if routed_evidence is not None:
                            residual_latent = routed_evidence[
                                "audio_novelty_latent"
                            ]
                            face_latent = routed_evidence.get("anchor_latent", routed_evidence["face_latent"])
                        else:
                            residual_latent = projector.residual_norm(
                                audio_latent - covered_latent
                            )
                            face_latent = projector.encode_face(
                                face_emb.to(projector_device)
                            )
                        pairwise_logits = (
                            projector.compute_pairwise_gate_logits(
                                residual_latent,
                                face_latent,
                            )
                        )
                        positive_logits = pairwise_logits.diagonal()
                        negative_mask = (
                            valid_gate.unsqueeze(1)
                            & valid_gate.unsqueeze(0)
                            & (labels.unsqueeze(1) != labels.unsqueeze(0))
                        )
                        ranking_valid = negative_mask.any(dim=1)
                        if ranking_valid.any():
                            negative_logits = pairwise_logits.masked_fill(
                                ~negative_mask,
                                torch.finfo(pairwise_logits.dtype).min,
                            ).max(dim=1).values
                            face_ranking_loss = F.relu(
                                self.face_validation_ranking_margin
                                - positive_logits[ranking_valid]
                                + negative_logits[ranking_valid]
                            ).mean().to(original_input_ids.device)
                            positive_gate = torch.sigmoid(
                                positive_logits[ranking_valid]
                            )
                            face_negative_gate = torch.sigmoid(
                                negative_logits[ranking_valid]
                            )
                            face_gate_gap = (
                                positive_gate.mean()
                                - face_negative_gate.mean()
                            ).to(original_input_ids.device)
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
                    self.output_marker_ids,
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
            valid_audio = torch.as_tensor(
                (
                    has_raw_audio
                    if has_raw_audio is not None
                    else [True] * audio_latent.shape[0]
                ),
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
                model,
                inputs["input_ids"],
                inputs["attention_mask"],
                inputs["labels"],
                raw_audio_embs,
                has_raw_audio,
            )
            outputs = model(**prefixed_inputs, output_hidden_states=needs_hidden_states)
        else:
            outputs = model(**inputs, output_hidden_states=needs_hidden_states)
        ce_loss    = outputs.loss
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
                    head_dtype = model.audio_emotion_head.weight.dtype
                    logits = model.audio_emotion_head(valid_repr.to(dtype=head_dtype))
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
                + self.face_validation_target_weight * face_target_loss
                + self.face_validation_ranking_weight * face_ranking_loss
                + self.raw_audio_aux_weight * audio_aux_loss
                + self.raw_audio_scl_weight * audio_scl_loss
            )
            if model.training:
                self.total_ce_loss    += ce_loss.detach().item()
                self.total_align_loss += align_loss.detach().item()
                self.total_audio_aux_loss += audio_aux_loss.detach().item()
                self.total_audio_scl_loss += audio_scl_loss.detach().item()
                self.total_audio_coverage_loss += audio_coverage_loss.detach().item()
                self.total_audio_delta_loss += audio_delta_loss.detach().item()
                self.total_face_gate_loss += face_gate_loss.detach().item()
                self.total_face_target_loss += face_target_loss.detach().item()
                self.total_face_ranking_loss += (
                    face_ranking_loss.detach().item()
                )
                if self.face_validated_prompt_residual:
                    self.total_face_gate_value += face_gate.detach().mean().item()
                    if face_negative_gate is not None:
                        self.total_face_negative_gate_value += (
                            face_negative_gate.detach().mean().item()
                        )
                        self.face_ranking_step_count += 1
                    if face_gate_gap is not None:
                        self.total_face_gate_gap += face_gate_gap.detach().item()
                self.cur_step_count   += 1
            return (total_loss, outputs) if return_outputs else total_loss

        batch_size = original_input_ids.shape[0]

       
        if face_descs_batch is None:
            face_descs_batch = [""] * batch_size
        if has_real_batch is None:
            has_real_batch = [False] * batch_size
        if clip_embs_batch is None:
            clip_embs_batch = torch.zeros(batch_size, 512, device=inputs["input_ids"].device)

        
        facs_vecs, clip_embs_list = [], []

        for i in range(batch_size):
            if not has_real_batch[i]:
                continue

            seq = original_input_ids[i]
            face_desc = face_descs_batch[i]
            fs, fe    = self._find_face_span(seq, face_desc)

            if fe > fs:
                facs_vec = outputs.hidden_states[-1][i, prefix_len + fs:prefix_len + fe].mean(dim=0)
            else:
                
                prompt_mask = original_labels[i] == -100
                if not prompt_mask.any():
                    continue
                facs_vec = outputs.hidden_states[-1][i][prompt_mask].mean(dim=0)

            facs_vecs.append(facs_vec)
            clip_embs_list.append(clip_embs_batch[i])

        
        if len(facs_vecs) >= 2:
            proj_device = next(self.model.projector.parameters()).device
            facs_stacked     = torch.stack(facs_vecs)
            facs_stacked     = facs_stacked.to(proj_device)
            facs_projected   = self.model.projector(facs_stacked)
            clip_stacked     = torch.stack(clip_embs_list).to(proj_device)

            q   = F.normalize(facs_projected, p=2, dim=1)
            k   = F.normalize(clip_stacked,   p=2, dim=1)
            sim = torch.matmul(q, k.T) / self.align_temperature
            lbl = torch.arange(len(facs_vecs), device=proj_device)

            align_loss = (F.cross_entropy(sim,   lbl) +
                          F.cross_entropy(sim.T, lbl)) / 2
            align_loss = align_loss.to(ce_loss.device)

        total_loss = (
            ce_loss
            + self.align_weight * align_loss
            + self.prompt_residual_coverage_weight * audio_coverage_loss
            + self.prompt_residual_delta_weight * audio_delta_loss
            + self.face_validation_sparsity_weight * face_gate_loss
            + self.face_validation_target_weight * face_target_loss
            + self.face_validation_ranking_weight * face_ranking_loss
        )
        total_loss = total_loss + self.raw_audio_aux_weight * audio_aux_loss + self.raw_audio_scl_weight * audio_scl_loss


        if model.training:
            self.total_ce_loss    += ce_loss.detach().item()
            self.total_align_loss += align_loss.detach().item()
            self.total_audio_aux_loss += audio_aux_loss.detach().item()
            self.total_audio_scl_loss += audio_scl_loss.detach().item()
            self.total_audio_coverage_loss += audio_coverage_loss.detach().item()
            self.total_audio_delta_loss += audio_delta_loss.detach().item()
            self.total_face_gate_loss += face_gate_loss.detach().item()
            self.total_face_target_loss += face_target_loss.detach().item()
            self.total_face_ranking_loss += face_ranking_loss.detach().item()
            if self.face_validated_prompt_residual:
                self.total_face_gate_value += face_gate.detach().mean().item()
                if face_negative_gate is not None:
                    self.total_face_negative_gate_value += (
                        face_negative_gate.detach().mean().item()
                    )
                    self.face_ranking_step_count += 1
                if face_gate_gap is not None:
                    self.total_face_gate_gap += face_gate_gap.detach().item()
            self.cur_step_count   += 1

        return (total_loss, outputs) if return_outputs else total_loss

    def log(self, logs: dict, start_time=None) -> None:
        core_model = unwrap_parallel_model(self.model)
        if self.cur_step_count > 0:
            logs["ce_loss"]    = round(self.total_ce_loss    / self.cur_step_count, 4)
            logs["align_loss"] = round(self.total_align_loss / self.cur_step_count, 4)
            logs["audio_aux_loss"] = round(self.total_audio_aux_loss / self.cur_step_count, 4)
            logs["audio_scl_loss"] = round(self.total_audio_scl_loss / self.cur_step_count, 4)
            logs["audio_coverage_loss"] = round(
                self.total_audio_coverage_loss / self.cur_step_count,
                4,
            )
            logs["audio_delta_loss"] = round(
                self.total_audio_delta_loss / self.cur_step_count,
                4,
            )
            logs["face_gate_sparsity_loss"] = round(
                self.total_face_gate_loss / self.cur_step_count,
                4,
            )
            logs["face_gate_target_loss"] = round(
                self.total_face_target_loss / self.cur_step_count,
                4,
            )
            logs["face_gate_ranking_loss"] = round(
                self.total_face_ranking_loss / self.cur_step_count,
                4,
            )
            if self.face_validated_prompt_residual:
                logs["face_validation_gate"] = round(
                    self.total_face_gate_value / self.cur_step_count,
                    4,
                )
                ranking_steps = max(self.face_ranking_step_count, 1)
                logs["face_validation_negative_gate"] = round(
                    self.total_face_negative_gate_value / ranking_steps,
                    4,
                )
                logs["face_validation_gate_gap"] = round(
                    self.total_face_gate_gap / ranking_steps,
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
            logs["ce_loss"]    = 0.0
            logs["align_loss"] = 0.0
            logs["audio_aux_loss"] = 0.0
            logs["audio_scl_loss"] = 0.0
            logs["audio_coverage_loss"] = 0.0
            logs["audio_delta_loss"] = 0.0
            logs["face_gate_sparsity_loss"] = 0.0
            logs["face_gate_target_loss"] = 0.0
            logs["face_gate_ranking_loss"] = 0.0
        if self.residual_fusion_enabled:
            logs["audio_residual_loss"] = round(self.total_audio_residual_loss / self.cur_step_count, 4) if self.cur_step_count > 0 else 0.0
            if (
                hasattr(self.model, "audio_residual_head")
                and getattr(self.model.audio_residual_head, "gate_logit", None) is not None
            ):
                gate = torch.sigmoid(self.model.audio_residual_head.gate_logit.detach())
                logs["audio_residual_gate"] = round(float(gate.cpu()), 4)
        if (
            self.raw_audio_enabled
            and hasattr(self.model, "audio_projector")
            and getattr(self.model.audio_projector, "gate_logit", None) is not None
        ):
            gate = torch.sigmoid(self.model.audio_projector.gate_logit.detach())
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
        self.total_ce_loss    = 0.0
        self.total_align_loss = 0.0
        self.total_audio_aux_loss = 0.0
        self.total_audio_scl_loss = 0.0
        self.total_audio_residual_loss = 0.0
        self.total_audio_coverage_loss = 0.0
        self.total_audio_delta_loss = 0.0
        self.total_face_gate_loss = 0.0
        self.total_face_target_loss = 0.0
        self.total_face_ranking_loss = 0.0
        self.total_face_gate_value = 0.0
        self.total_face_negative_gate_value = 0.0
        self.total_face_gate_gap = 0.0
        self.face_ranking_step_count = 0
        self.total_late_fusion_loss = 0.0
        self.total_late_audio_loss = 0.0
        self.total_late_face_loss = 0.0
        self.total_late_gate_loss = 0.0
        self.total_late_gold_gate = 0.0
        self.total_late_negative_gate = 0.0
        self.total_late_help_target = 0.0
        self.cur_step_count   = 0
        super().log(logs, start_time)


def main():
    global OUTPUT_DIR
    seed_everything(int(os.environ.get("VAER_TRAIN_SEED", "42")))
    clip_align_enabled = clip_alignment_enabled()
    raw_audio_is_enabled = raw_audio_enabled()

    print("\n--- dataset ---")
    print(f"CLIP/FACS alignment enabled: {clip_align_enabled}")
    print(f"Raw audio enabled: {raw_audio_is_enabled}")
    if not 0.0 <= FACE_VALIDATION_TARGET_MEAN <= 1.0:
        raise ValueError("IEMOCAP_FACE_GATE_TARGET_MEAN must be in [0, 1]")
    if FACE_VALIDATION_TARGET_WEIGHT < 0:
        raise ValueError("IEMOCAP_FACE_GATE_TARGET_WEIGHT must be >= 0")
    if FACE_VALIDATION_RANKING_WEIGHT < 0:
        raise ValueError("IEMOCAP_FACE_GATE_RANKING_WEIGHT must be >= 0")
    if FACE_VALIDATION_RANKING_MARGIN < 0:
        raise ValueError("IEMOCAP_FACE_GATE_RANKING_MARGIN must be >= 0")
    if not 0.0 <= FACE_VALIDATION_WARMUP_RATIO <= 1.0:
        raise ValueError("IEMOCAP_FACE_GATE_WARMUP_RATIO must be in [0, 1]")
    if FACE_VALIDATION_SPARSITY_WEIGHT < 0:
        raise ValueError(
            "IEMOCAP_FACE_VALIDATION_SPARSITY_WEIGHT must be >= 0"
        )
    for name, value in [
        ("IEMOCAP_FACE_AUDIO_LATE_AUDIO_WEIGHT", FACE_AUDIO_LATE_AUDIO_WEIGHT),
        ("IEMOCAP_FACE_AUDIO_LATE_FACE_WEIGHT", FACE_AUDIO_LATE_FACE_WEIGHT),
        ("IEMOCAP_FACE_AUDIO_LATE_GATE_WEIGHT", FACE_AUDIO_LATE_GATE_WEIGHT),
        ("IEMOCAP_FACE_AUDIO_LATE_DELTA_WEIGHT", FACE_AUDIO_LATE_DELTA_WEIGHT),
    ]:
        if value < 0:
            raise ValueError(f"{name} must be >= 0")
    if not 0.0 <= FACE_AUDIO_LATE_WARMUP_RATIO <= 1.0:
        raise ValueError(
            "IEMOCAP_FACE_AUDIO_LATE_WARMUP_RATIO must be in [0, 1]"
        )
    if TRAIN_AUDIO_ONLY and not raw_audio_is_enabled:
        raise ValueError("IEMOCAP_TRAIN_AUDIO_ONLY=1 requires IEMOCAP_ENABLE_RAW_AUDIO=1")
    if TRAIN_AUDIO_ONLY and clip_align_enabled:
        raise ValueError("IEMOCAP_TRAIN_AUDIO_ONLY=1 expects NEWWORK_ENABLE_CLIP_ALIGN=0")
    if RESIDUAL_FUSION_ENABLED and not raw_audio_is_enabled:
        raise ValueError("IEMOCAP_RAW_AUDIO_RESIDUAL_FUSION=1 requires IEMOCAP_ENABLE_RAW_AUDIO=1")
    if PROMPT_RESIDUAL_ENABLED and not raw_audio_is_enabled:
        raise ValueError(
            "IEMOCAP_RAW_AUDIO_PROMPT_RESIDUAL=1 requires "
            "IEMOCAP_ENABLE_RAW_AUDIO=1"
        )
    if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED and not PROMPT_RESIDUAL_ENABLED:
        raise ValueError(
            "IEMOCAP_FACE_VALIDATED_PROMPT_RESIDUAL=1 requires "
            "IEMOCAP_RAW_AUDIO_PROMPT_RESIDUAL=1"
        )
    if FACE_AUDIO_LATE_FUSION_ENABLED and not raw_audio_is_enabled:
        raise ValueError(
            "IEMOCAP_FACE_AUDIO_LATE_FUSION=1 requires "
            "IEMOCAP_ENABLE_RAW_AUDIO=1"
        )
    if FACE_AUDIO_LATE_FUSION_ENABLED and (
        PROMPT_RESIDUAL_ENABLED or RESIDUAL_FUSION_ENABLED
    ):
        raise ValueError(
            "Face-audio late fusion is a separate experiment from prompt "
            "residual and residual fusion"
        )
    if PROMPT_RESIDUAL_ENABLED and RESIDUAL_FUSION_ENABLED:
        raise ValueError(
            "Prompt residual and late residual fusion are separate experiments"
        )
    if RESIDUAL_FUSION_ENABLED and clip_align_enabled:
        raise ValueError("IEMOCAP_RAW_AUDIO_RESIDUAL_FUSION=1 expects NEWWORK_ENABLE_CLIP_ALIGN=0")
    if PROMPT_RESIDUAL_ENABLED and (
        RAW_AUDIO_AUX_WEIGHT > 0 or RAW_AUDIO_SCL_WEIGHT > 0
    ):
        raise ValueError(
            "Prompt residual mode requires IEMOCAP_RAW_AUDIO_AUX_WEIGHT=0 "
            "and IEMOCAP_RAW_AUDIO_SCL_WEIGHT=0"
        )
    if FACE_AUDIO_LATE_FUSION_ENABLED and (
        RAW_AUDIO_AUX_WEIGHT > 0 or RAW_AUDIO_SCL_WEIGHT > 0
    ):
        raise ValueError(
            "Face-audio late fusion has its own auxiliary losses; set "
            "IEMOCAP_RAW_AUDIO_AUX_WEIGHT=0 and "
            "IEMOCAP_RAW_AUDIO_SCL_WEIGHT=0"
        )
    if WARM_START_ADAPTER:
        print(f"Warm-start adapter: {WARM_START_ADAPTER}")
        print(f"Freeze warm-start LoRA: {FREEZE_WARM_START_LORA}")
        print(f"Train audio modules only: {TRAIN_AUDIO_ONLY}")
    if RESIDUAL_FUSION_ENABLED:
        print(f"Residual fusion enabled: {RESIDUAL_FUSION_ENABLED}")
        print(f"Residual fusion alpha: {RESIDUAL_FUSION_ALPHA}")
        print(f"Residual fusion loss weight: {RESIDUAL_FUSION_LOSS_WEIGHT}")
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
        if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED:
            print("Face-validated prompt residual enabled: True")
            print(f"Face validation gate init: {FACE_VALIDATION_GATE_INIT}")
            print(
                "Face validation missing-face gate: "
                f"{FACE_VALIDATION_MISSING_GATE}"
            )
            print(
                "Face validation sparsity loss weight: "
                f"{FACE_VALIDATION_SPARSITY_WEIGHT}"
            )
            print(
                "Face validation target gate mean: "
                f"{FACE_VALIDATION_TARGET_MEAN}"
            )
            print(
                "Face validation target loss weight: "
                f"{FACE_VALIDATION_TARGET_WEIGHT}"
            )
            print(
                "Face validation ranking loss: "
                f"weight={FACE_VALIDATION_RANKING_WEIGHT}, "
                f"margin={FACE_VALIDATION_RANKING_MARGIN}"
            )
            print(
                "Face validation gate warmup ratio: "
                f"{FACE_VALIDATION_WARMUP_RATIO}"
            )
            print(
                "Face validation cosine feature: "
                f"{FACE_VALIDATION_USE_COSINE}"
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
    raw_audio_dim = None
    train_face_embeddings = None
    face_dim = None
    if raw_audio_is_enabled:
        train_audio_embeddings, raw_audio_dim, train_audio_meta = load_audio_embedding_table(
            TRAIN_RAW_AUDIO_EMB_PATH
        )
        print(
            f"Loaded raw audio embeddings: train={len(train_audio_embeddings)} "
            f"dim={raw_audio_dim}"
        )
        print(f"Train audio encoder: {train_audio_meta.get('model_id', 'unknown')}")
    if FACE_AUDIO_LATE_FUSION_ENABLED:
        if not os.path.exists(TRAIN_FACE_EMB_PATH):
            raise FileNotFoundError(
                f"Face embedding file not found: {TRAIN_FACE_EMB_PATH}. "
                "Generate it with: python -m "
                "VACE_IEMOCAP.precompute_iemocap_pkl_face_embeddings "
                "--split all"
            )
        train_face_embeddings, face_dim, face_meta = (
            load_audio_embedding_table(TRAIN_FACE_EMB_PATH)
        )
        print(
            "Loaded direct face embeddings: "
            f"train={len(train_face_embeddings)} dim={face_dim}"
        )
        print(f"Face encoder: {face_meta.get('model_id', 'unknown')}")

    train_dataset = build_iemocap_dataset(
        TIMELINE_CSV,
        FACE_JSON,
        AUDIO_JSON,
        CLIP_EMB_PATH if clip_align_enabled else None,
        train_audio_embeddings,
        raw_audio_dim,
        train_face_embeddings,
        face_dim,
        split='train',
    )
    if raw_audio_is_enabled:
        audio_coverage = (
            sum(bool(value) for value in train_dataset["has_raw_audio"])
            / max(len(train_dataset), 1)
        )
        print(f"Train raw-audio coverage: {audio_coverage:.2%}")
        if (
            PROMPT_RESIDUAL_ENABLED
            and audio_coverage < PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE
        ):
            raise ValueError(
                f"Train raw-audio coverage {audio_coverage:.2%} is below "
                f"{PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE:.2%}"
            )
    if FACE_AUDIO_LATE_FUSION_ENABLED:
        face_coverage = (
            sum(bool(value) for value in train_dataset["has_face_evidence"])
            / max(len(train_dataset), 1)
        )
        print(f"Train direct-face coverage: {face_coverage:.2%}")
        if face_coverage < 0.90:
            raise ValueError(
                f"Train direct-face coverage {face_coverage:.2%} is below 90%"
            )
    print(f"train num: {len(train_dataset)}")
    use_bf16 = use_bf16_training()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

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
    tokenizer.pad_token = tokenizer.eos_token

    model = load_causal_lm(
        MODEL_ID,
        quantization_config=bnb_config,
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
            task_type="CAUSAL_LM"
        )
        model = get_peft_model(model, peft_config)


    if TRAIN_AUDIO_ONLY or RESIDUAL_FUSION_ENABLED:
        freeze_model_parameters(model)

    torch.manual_seed(int(os.environ.get("VAER_TRAIN_SEED", "42")))
    hidden_size = int(model.config.hidden_size)
    if clip_align_enabled:
        model.projector = FACSToCLIPProjector(hidden_size=hidden_size, clip_dim=512)
        model.projector.to(model.device)
    if raw_audio_is_enabled:
        if RESIDUAL_FUSION_ENABLED:
            if RAW_AUDIO_AUX_WEIGHT > 0 or RAW_AUDIO_SCL_WEIGHT > 0:
                raise ValueError(
                    "Residual fusion mode does not support audio aux / SCL losses; set them to 0."
                )
            model.audio_residual_head = AudioResidualFusionHead(
                audio_dim=raw_audio_dim,
                num_classes=len(VALID_EMOTIONS),
                bottleneck_dim=RESIDUAL_FUSION_BOTTLENECK_DIM,
                use_gate=RAW_AUDIO_USE_GATE,
                gate_init=RAW_AUDIO_GATE_INIT,
            )
            model.audio_residual_head.to(model.device)
        elif FACE_AUDIO_LATE_FUSION_ENABLED:
            if face_dim is None:
                raise RuntimeError(
                    "face_dim is missing for face-audio late fusion"
                )
            model.face_audio_late_fusion_head = (
                FaceValidatedAudioLateFusionHead(
                    audio_dim=raw_audio_dim,
                    face_dim=face_dim,
                    num_classes=len(VALID_EMOTIONS),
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
                "hidden_size": hidden_size,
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
                projector_kwargs["use_cosine_feature"] = (
                    FACE_VALIDATION_USE_COSINE
                )
            model.audio_prompt_residual_projector = projector_class(
                **projector_kwargs
            )
            model.audio_prompt_residual_projector.to(model.device)
        else:
            model.audio_projector = AudioPrefixProjector(
                audio_dim=raw_audio_dim,
                hidden_size=hidden_size,
                num_audio_tokens=RAW_AUDIO_TOKENS,
                bottleneck_dim=RAW_AUDIO_BOTTLENECK_DIM,
                use_gate=RAW_AUDIO_USE_GATE,
                gate_init=RAW_AUDIO_GATE_INIT,
            )
            model.audio_projector.to(model.device)
            if RAW_AUDIO_AUX_WEIGHT > 0:
                model.audio_emotion_head = nn.Linear(
                    hidden_size,
                    len(VALID_EMOTIONS),
                )
                model.audio_emotion_head.to(model.device)
    if not use_bf16:
        normalize_trainable_parameter_dtype(model)
    model.print_trainable_parameters()

    training_args = SFTConfig(
        ddp_find_unused_parameters=True,
        output_dir=OUTPUT_DIR,
        seed=int(os.environ.get("VAER_TRAIN_SEED", "42")),
        data_seed=int(os.environ.get("VAER_TRAIN_SEED", "42")),
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACC_STEPS,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        logging_steps=10,
        save_strategy="epoch",
        optim="paged_adamw_32bit",
        fp16=not use_bf16,
        bf16=use_bf16,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to="none",
        remove_unused_columns=False,
        max_length=1024,
        loss_type="nll",
    )

    collator = CollatorWithCLIP(tokenizer=tokenizer)

    sample    = train_dataset[0]
    tokenized_flat = {k: v.squeeze(0) for k, v in tokenizer(sample["text"], return_tensors='pt').items()}
    fake_example   = {
        **tokenized_flat,
        "clip_emb":      sample["clip_emb"],
        "face_desc":     sample["face_desc"],
        "audio_desc":    sample["audio_desc"],
        "has_real_face": sample["has_real_face"],
        "has_face_evidence": sample["has_face_evidence"],
    }
    if raw_audio_is_enabled and "raw_audio_emb" in sample:
        fake_example["raw_audio_emb"] = sample["raw_audio_emb"]
        fake_example["has_raw_audio"] = sample["has_raw_audio"]
        fake_example["emotion_id"] = sample["emotion_id"]
    if "face_emb" in sample:
        fake_example["face_emb"] = sample["face_emb"]
    labels_check   = collator([fake_example])["labels"]
    valid_ids      = labels_check[0][labels_check[0] != -100]
    print(f"Collator valid label tokens: {len(valid_ids)}")
    print(f"Decoded label tokens: {[tokenizer.decode([t]) for t in valid_ids.tolist()]}")



    trainer.train()

    if not trainer.is_world_process_zero():
        return

    trained_model = unwrap_parallel_model(trainer.model)
    trained_model.save_pretrained(OUTPUT_DIR)
    save_backbone_manifest(OUTPUT_DIR, MODEL_ID, tokenizer)
    if raw_audio_is_enabled:
        raw_audio_payload = {
            "base_model_id": MODEL_ID,
            "residual_mode": RESIDUAL_FUSION_ENABLED,
            "prompt_residual_mode": PROMPT_RESIDUAL_ENABLED,
            "face_audio_late_fusion_mode": FACE_AUDIO_LATE_FUSION_ENABLED,
            "face_validated_prompt_residual": (
                FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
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
            "warm_start_adapter": WARM_START_ADAPTER,
            "freeze_warm_start_lora": FREEZE_WARM_START_LORA,
            "train_audio_only": TRAIN_AUDIO_ONLY,
            "emotions": VALID_EMOTIONS,
            "train_embedding_path": TRAIN_RAW_AUDIO_EMB_PATH,
        }
        if FACE_AUDIO_LATE_FUSION_ENABLED:
            raw_audio_payload.update(
                {
                    "face_dim": face_dim,
                    "bottleneck_dim": FACE_AUDIO_LATE_BOTTLENECK_DIM,
                    "gate_hidden_dim": FACE_AUDIO_LATE_GATE_HIDDEN_DIM,
                    "gate_init": FACE_AUDIO_LATE_GATE_INIT,
                    "fusion_scale": FACE_AUDIO_LATE_FUSION_SCALE,
                    "audio_loss_weight": FACE_AUDIO_LATE_AUDIO_WEIGHT,
                    "face_loss_weight": FACE_AUDIO_LATE_FACE_WEIGHT,
                    "gate_loss_weight": FACE_AUDIO_LATE_GATE_WEIGHT,
                    "delta_loss_weight": FACE_AUDIO_LATE_DELTA_WEIGHT,
                    "gate_warmup_ratio": FACE_AUDIO_LATE_WARMUP_RATIO,
                    "train_face_embedding_path": TRAIN_FACE_EMB_PATH,
                    "fusion_location": "post_qwen_class_logits",
                    "gate_type": "classwise_audio_face_evidence",
                    "gate_objective": (
                        "helpfulness_bce_with_shuffled_face_negatives"
                    ),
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
                    "face_validation_target_mean": (
                        FACE_VALIDATION_TARGET_MEAN
                    ),
                    "face_validation_target_weight": (
                        FACE_VALIDATION_TARGET_WEIGHT
                    ),
                    "face_validation_ranking_weight": (
                        FACE_VALIDATION_RANKING_WEIGHT
                    ),
                    "face_validation_ranking_margin": (
                        FACE_VALIDATION_RANKING_MARGIN
                    ),
                    "face_validation_warmup_ratio": (
                        FACE_VALIDATION_WARMUP_RATIO
                    ),
                    "face_validation_use_cosine": (
                        FACE_VALIDATION_USE_COSINE
                    ),
                    "face_gate_objective_version": 3,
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
                    "face_gate_negative_strategy": (
                        "hardest_different_emotion_in_batch"
                    ),
                    "face_gate_ranking_space": "pre_sigmoid_logit",
                    "coverage_loss_weight": PROMPT_RESIDUAL_COVERAGE_WEIGHT,
                    "delta_loss_weight": PROMPT_RESIDUAL_DELTA_WEIGHT,
                    "fusion_location": (
                        "vision_text_audio_prompt_span_additive"
                        if FACE_VALIDATED_PROMPT_RESIDUAL_ENABLED
                        else "vocal_tone_embedding_additive"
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
    print(f"saved: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
