from common.vaer_diagnostics import diagnostics_enabled
from common.visual_contrastive_generation import token_contrastive_kwargs
import os
from VACE_MELD.project_paths import (
    AUDIO_EMBEDDINGS_ROOT,
    BASE_MODEL_ID as CONFIGURED_BASE_MODEL_ID,
    HF_CACHE,
    LEGACY_NEWWORK_ROOT,
    PREDICTIONS_ROOT,
    PROJECT_ROOT,
    ensure_output_dirs,
    model_variant_suffix,
    resolve_adapter,
    variant_name,
)
from common.backbones import evidence_marker_ids, base_model, configure_tokenizer, validate_adapter, chat_tokenizer_kwargs
from common.backbone_embeddings import tag_embeddings
from common.modality_control import router_inputs, injection_kwargs, checkpoint_modalities, contrast_modality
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
)

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE)
import json
import random
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report
from common.visual_contrastive import VisualContrastiveConfig, visual_contrastive_predictions, report_contrastive_comparison
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import PeftModel
from common.model_loading import load_causal_lm
from common.models import apply_generation_chat_template
from VACE_MELD.prompt_ablation_common import (
    BASELINE_CONFIG,
    build_context,
    build_instruction,
)
BASE_MODEL_ID = base_model("meld")
RAW_AUDIO_ENV = "NEWWORK_ENABLE_RAW_AUDIO"
RAW_AUDIO_RESIDUAL_ENV = "MELD_RAW_AUDIO_RESIDUAL_FUSION"
RAW_AUDIO_PROMPT_RESIDUAL_ENV = "MELD_RAW_AUDIO_PROMPT_RESIDUAL"
FACE_VALIDATED_PROMPT_RESIDUAL_ENV = "MELD_FACE_VALIDATED_PROMPT_RESIDUAL"
FACE_AUDIO_LATE_FUSION_ENV = "MELD_FACE_AUDIO_LATE_FUSION"
RAW_AUDIO_MODULES_NAME = "raw_audio_modules.pt"
CONTEXT_TURNS = int(os.environ.get("MELD_CONTEXT_TURNS", "3"))
RESIDUAL_FUSION_ALPHA = float(os.environ.get("MELD_RAW_AUDIO_RESIDUAL_ALPHA", "0.35"))
RESIDUAL_TEXT_CONF_THRESHOLD = float(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_TEXT_CONF_THRESHOLD", "0.60")
)
RESIDUAL_TEXT_MARGIN_THRESHOLD = float(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_TEXT_MARGIN_THRESHOLD", "0.15")
)
RESIDUAL_AUDIO_CONF_THRESHOLD = float(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_AUDIO_CONF_THRESHOLD", "0.65")
)
RESIDUAL_AUDIO_MARGIN_THRESHOLD = float(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_AUDIO_MARGIN_THRESHOLD", "0.15")
)
RESIDUAL_AUDIO_ADVANTAGE_THRESHOLD = float(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_AUDIO_ADVANTAGE_THRESHOLD", "0.20")
)
RESIDUAL_TEXT_TEMPERATURE = float(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_TEXT_TEMPERATURE", "1.0")
)
RESIDUAL_AUDIO_TEMPERATURE = float(
    os.environ.get("MELD_RAW_AUDIO_RESIDUAL_AUDIO_TEMPERATURE", "1.5")
)
PROMPT_RESIDUAL_SCALE = float(
    os.environ.get("MELD_RAW_AUDIO_PROMPT_SCALE", "1.0")
)
FACE_AUDIO_LATE_FUSION_SCALE = float(
    os.environ.get("MELD_FACE_AUDIO_LATE_FUSION_SCALE", "1.0")
)
PROMPT_RESIDUAL_MIN_FACE_COVERAGE = float(
    os.environ.get("MELD_PROMPT_RESIDUAL_TEST_MIN_FACE_COVERAGE", "0.90")
)
PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE = float(
    os.environ.get("MELD_PROMPT_RESIDUAL_TEST_MIN_AUDIO_COVERAGE", "0.90")
)
SHUFFLE_FACE_VALIDATION = parse_bool_env(
    os.environ.get("MELD_SHUFFLE_FACE_VALIDATION"),
    default=False,
)
SHUFFLE_FACE_VALIDATION_SEED = int(
    os.environ.get("MELD_SHUFFLE_FACE_VALIDATION_SEED", "42")
)
RESIDUAL_EXACT_TEXT_SCORING = parse_bool_env(
    os.environ.get("MELD_RESIDUAL_EXACT_TEXT_SCORING"),
    default=False,
)
RESIDUAL_ALLOWED_CLASSES = {
    value.strip().lower()
    for value in os.environ.get(
        "MELD_RAW_AUDIO_RESIDUAL_ALLOWED_CLASSES",
        "fear,disgust",
    ).split(",")
    if value.strip()
}
DEVICE_MAP = os.environ.get("NEWWORK_DEVICE_MAP", "auto")


def raw_audio_enabled() -> bool:
    return parse_bool_env(os.environ.get(RAW_AUDIO_ENV), default=False)


def residual_fusion_enabled() -> bool:
    return parse_bool_env(os.environ.get(RAW_AUDIO_RESIDUAL_ENV), default=False)


def prompt_residual_enabled() -> bool:
    return parse_bool_env(
        os.environ.get(RAW_AUDIO_PROMPT_RESIDUAL_ENV),
        default=False,
    )


def face_validated_prompt_residual_enabled() -> bool:
    return parse_bool_env(
        os.environ.get(FACE_VALIDATED_PROMPT_RESIDUAL_ENV),
        default=False,
    )


def face_audio_late_fusion_enabled() -> bool:
    return parse_bool_env(
        os.environ.get(FACE_AUDIO_LATE_FUSION_ENV),
        default=False,
    )


def default_adapter_name() -> str:
    base_name = "qwen_meld_emotion_lora_facs_align20_audio_fixed"
    if raw_audio_enabled():
        base_name += f"_raw_audio_ctx{CONTEXT_TURNS}"
        if prompt_residual_enabled():
            base_name += "_prompt_residual"
            if face_validated_prompt_residual_enabled():
                base_name += "_face_validated"
        elif face_audio_late_fusion_enabled():
            base_name += "_face_audio_late_fusion"
        elif residual_fusion_enabled():
            base_name += "_residual"
        if parse_bool_env(os.environ.get("MELD_RAW_AUDIO_USE_GATE"), default=False):
            base_name += "_gated"
    elif CONTEXT_TURNS != 1:
        base_name += f"_ctx{CONTEXT_TURNS}"
    return variant_name(base_name)


LORA_ADAPTER_DIR = os.environ.get(
    "MELD_ADAPTER_DIR",
    str(resolve_adapter("meld_vaer_router")),
)
TEST_CSV = os.environ.get(
    "MELD_TEST_CSV",
    str(PROJECT_ROOT / "assets" / "meld" / "test_sent_emo.csv"),
)
TEST_FACE_JSON = os.environ.get(
    "MELD_TEST_FACE_JSON",
    str(PROJECT_ROOT / "assets" / "meld" / "au_data.json"),
)
TEST_AUDIO_JSON = os.environ.get(
    "MELD_TEST_AUDIO_JSON",
    str(PROJECT_ROOT / "assets" / "meld" / "audio_data.json"),
)
DEFAULT_TEST_FACE_EMB_PATH = (
    PROJECT_ROOT / "artifacts" / "face_embeddings" / "meld_test_visual_342.pt"
)
TEST_FACE_EMB_PATH = os.environ.get(
    "MELD_TEST_FACE_EMB_PATH",
    str(DEFAULT_TEST_FACE_EMB_PATH),
)

OUTPUT_CSV = str(
    PREDICTIONS_ROOT
    / os.environ.get(
        "MELD_OUTPUT_CSV_NAME",
        f"llm_test_predictions_{default_adapter_name()}.csv",
    )
)
OUTPUT_CSV = os.environ.get('MELD_EVAL_OUTPUT_CSV', OUTPUT_CSV)
VALID_EMOTIONS = ['neutral', 'surprise', 'fear', 'sadness', 'joy', 'disgust', 'anger']
EMOTION_TO_ID = {emotion: idx for idx, emotion in enumerate(VALID_EMOTIONS)}
UNKNOWN_RESIDUAL_CLASSES = RESIDUAL_ALLOWED_CLASSES - set(VALID_EMOTIONS)
if UNKNOWN_RESIDUAL_CLASSES:
    raise ValueError(
        "Unknown MELD_RAW_AUDIO_RESIDUAL_ALLOWED_CLASSES values: "
        f"{sorted(UNKNOWN_RESIDUAL_CLASSES)}"
    )
USE_LORA_ADAPTER = True
BATCH_SIZE = int(os.environ.get("MELD_EVAL_BATCH_SIZE", "8"))
MAX_NEW_TOKENS = int(os.environ.get("MELD_EVAL_MAX_NEW_TOKENS", "10"))
DEFAULT_TEST_AUDIO_EMB_PATH = (
    AUDIO_EMBEDDINGS_ROOT / "meld_test_microsoft_wavlm_base_plus_late4.pt"
)
TEST_RAW_AUDIO_EMB_PATH = os.environ.get(
    "MELD_TEST_RAW_AUDIO_EMB_PATH",
    str(DEFAULT_TEST_AUDIO_EMB_PATH),
)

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


def build_test_prompts(
    csv_path,
    face_json_path,
    audio_json_path,
    require_prompt_residual_cues=False,
    require_face_validation=False,
):
    if not os.path.exists(face_json_path):
        raise FileNotFoundError(f"MELD face cue file not found: {face_json_path}")
    if not os.path.exists(audio_json_path):
        raise FileNotFoundError(f"MELD audio cue file not found: {audio_json_path}")

    df = pd.read_csv(csv_path)
    
    face_descs = load_normalized_face_json(face_json_path)
    audio_descs = json.load(open(audio_json_path, 'r', encoding='utf-8')) if os.path.exists(audio_json_path) else {}
    raw_audio_embeddings = None
    raw_audio_dim = None
    if raw_audio_enabled():
        raw_audio_embeddings, raw_audio_dim, _ = load_audio_embedding_table(
            TEST_RAW_AUDIO_EMB_PATH
        )
    face_embeddings = None
    face_dim = None
    if (
        require_face_validation
        or face_validated_prompt_residual_enabled()
        or face_audio_late_fusion_enabled()
    ):
        face_embeddings, face_dim, face_meta = load_audio_embedding_table(
            TEST_FACE_EMB_PATH
        )
        print(
            "Loaded face-validation embeddings: "
            f"test={len(face_embeddings)} dim={face_dim} "
            f"encoder={face_meta.get('model_id', 'unknown')}"
        )

    utterances = {
        (row["Dialogue_ID"], row["Utterance_ID"]): row["Utterance"]
        for _, row in df.iterrows()
    }
    prompt_config = dict(BASELINE_CONFIG, context_turns=CONTEXT_TURNS)

    prompts = []
    true_labels = []
    metadata = []
    visual_cue_count = 0
    audio_cue_count = 0
    
    for _, row in df.iterrows():
        d_id, u_id = row['Dialogue_ID'], row['Utterance_ID']
        file_id = f"dia{d_id}_utt{u_id}"
        
        
        
        face_desc = face_descs.get(file_id, "Facial information is unavailable.")
        audio_info = audio_descs.get(file_id, {})
        audio_desc = audio_info.get("combined", "Normal speech.") if isinstance(audio_info, dict) else "Normal speech."
        visual_cue_count += int(file_id in face_descs and bool(str(face_desc).strip()))
        audio_cue_count += int(
            file_id in audio_descs
            and bool(str(audio_desc).strip())
            and audio_desc != "Normal speech."
        )
        current_text = row['Utterance']
        context_text = build_context(
            d_id,
            u_id,
            utterances,
            audio_descs,
            prompt_config,
        )
        instruction = build_instruction(
            row.get("Speaker", "Unknown"),
            context_text,
            face_desc,
            audio_desc,
            current_text,
            prompt_config,
        )
        
        prompts.append(instruction)
        true_labels.append(row['Emotion'].lower())
        face_emb = (
            face_embeddings.get(file_id)
            if face_embeddings is not None
            else None
        )
        metadata.append({
            'Dialogue_ID': d_id,
            'Utterance_ID': u_id,
            'Text': current_text,
            'True_Label': row['Emotion'].lower(),
            'audio_desc': audio_desc,
            'face_desc': face_desc,
            'has_face_evidence': (
                face_emb is not None
                if face_embeddings is not None
                else bool(file_id in face_descs and str(face_desc).strip())
            ),
            'has_direct_face': face_emb is not None
            if face_embeddings is not None
            else False,
        })
        if face_dim is not None:
            if face_emb is None:
                face_emb = torch.zeros(face_dim)
            metadata[-1]["face_emb"] = face_emb.tolist()
        if raw_audio_dim is not None:
            raw_audio_emb = raw_audio_embeddings.get(file_id)
            metadata[-1]["has_raw_audio"] = raw_audio_emb is not None
            if raw_audio_emb is None:
                raw_audio_emb = torch.zeros(raw_audio_dim)
            metadata[-1]["raw_audio_emb"] = raw_audio_emb.tolist()

    sample_count = max(len(prompts), 1)
    face_coverage = visual_cue_count / sample_count
    audio_coverage = audio_cue_count / sample_count
    print(
        f"Test cue coverage: face={face_coverage:.2%}, "
        f"audio={audio_coverage:.2%}"
    )
    if require_prompt_residual_cues:
        if face_coverage < PROMPT_RESIDUAL_MIN_FACE_COVERAGE:
            raise ValueError(
                f"Test face cue coverage {face_coverage:.2%} is below "
                f"{PROMPT_RESIDUAL_MIN_FACE_COVERAGE:.2%}"
            )
        if audio_coverage < PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE:
            raise ValueError(
                f"Test audio-description coverage {audio_coverage:.2%} is "
                f"below {PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE:.2%}"
            )
    return prompts, true_labels, metadata


def parse_emotion(output_text):
    output_lower = output_text.lower()
    for emo in VALID_EMOTIONS:
        if emo in output_lower:
            return emo
    return 'neutral'


def get_primary_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def move_batch_to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def pool_audio_descriptions(model, tokenizer, descriptions):
    tokenized = tokenizer(
        list(descriptions),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=192,
    )
    embedding_layer = model.get_input_embeddings()
    device = embedding_layer.weight.device
    description_ids = tokenized["input_ids"].to(device)
    description_mask = tokenized["attention_mask"].to(device)
    description_embeds = embedding_layer(description_ids)
    mask = description_mask.to(description_embeds.dtype).unsqueeze(-1)
    return (description_embeds * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def build_evidence_spans(tokenizer, input_ids):
    facial_marker = evidence_marker_ids(tokenizer,
        "[Facial Expression]:",
        add_special_tokens=False,
    )
    vocal_marker = evidence_marker_ids(tokenizer,
        "[Vocal Tone]:",
        add_special_tokens=False,
    )
    dialogue_marker = evidence_marker_ids(tokenizer,
        "[Current Dialogue]:",
        add_special_tokens=False,
    )
    output_marker = evidence_marker_ids(tokenizer,
        "Output exactly one of the following emotions:",
        add_special_tokens=False,
    )
    return {
        "visual": find_optional_bounded_content_spans(
            input_ids,
            facial_marker,
            vocal_marker,
        ),
        "audio": find_bounded_content_spans(
            input_ids,
            vocal_marker,
            dialogue_marker,
        ),
        "text": find_optional_bounded_content_spans(
            input_ids,
            dialogue_marker,
            output_marker,
        ),
    }


def build_label_token_ids(tokenizer):
    label_options = {}
    for emo in VALID_EMOTIONS:
        variants = []
        for text in (emo, " " + emo, emo.capitalize()):
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            if token_ids and token_ids not in variants:
                variants.append(token_ids)
        label_options[emo] = variants
    return label_options


def score_text_emotions_exact(model, tokenizer, prompts):
    from torch.nn import functional as F

    tokenizer.padding_side = "left"
    device = get_primary_device(model)
    chat_prompts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        chat_prompts.append(apply_generation_chat_template(tokenizer, messages))

    tokenized = tokenizer(
        chat_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
                **chat_tokenizer_kwargs(tokenizer),
    )
    tokenized = move_batch_to_device(tokenized, device)
    label_token_ids = build_label_token_ids(tokenizer)

    seqs = []
    meta = []
    for sample_idx, prompt_ids in enumerate(tokenized["input_ids"]):
        prompt_mask = tokenized["attention_mask"][sample_idx].bool()
        prompt_tokens = prompt_ids[prompt_mask].tolist()
        for label_idx, emo in enumerate(VALID_EMOTIONS):
            for variant_idx, variant_ids in enumerate(label_token_ids[emo]):
                seqs.append(prompt_tokens + variant_ids)
                meta.append((sample_idx, label_idx, variant_idx, len(variant_ids)))

    padded = tokenizer.pad({"input_ids": seqs}, padding=True, return_tensors="pt")
    padded = move_batch_to_device(padded, device)
    with torch.no_grad():
        outputs = model(
            input_ids=padded["input_ids"],
            attention_mask=padded["attention_mask"],
        )
    logits = outputs.logits
    batch_max_len = padded["input_ids"].shape[1]
    scores = torch.full(
        (len(prompts), len(VALID_EMOTIONS)),
        float("-inf"),
        device=device,
    )

    for row_idx, (_, label_idx, _, cand_len) in enumerate(meta):
        start_pos = batch_max_len - cand_len - 1
        cand_seq = seqs[row_idx]
        cand_tokens = cand_seq[-cand_len:]
        score = 0.0
        for offset, token_id in enumerate(cand_tokens):
            log_probs = F.log_softmax(logits[row_idx, start_pos + offset], dim=-1)
            score += log_probs[token_id]
        score = score / max(cand_len, 1)
        scores[meta[row_idx][0], label_idx] = torch.maximum(
            scores[meta[row_idx][0], label_idx],
            score,
        )

    return scores


def score_text_emotions_fast(model, tokenizer, prompts):
    from torch.nn import functional as F

    tokenizer.padding_side = "left"
    device = get_primary_device(model)
    chat_prompts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        chat_prompts.append(apply_generation_chat_template(tokenizer, messages))

    tokenized = tokenizer(
        chat_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
                **chat_tokenizer_kwargs(tokenizer),
    )
    tokenized = move_batch_to_device(tokenized, device)
    with torch.no_grad():
        outputs = model(
            input_ids=tokenized["input_ids"],
            attention_mask=tokenized["attention_mask"],
        )
    positions = torch.arange(
        tokenized["attention_mask"].shape[1],
        device=device,
    ).unsqueeze(0)
    last_indices = positions.masked_fill(
        ~tokenized["attention_mask"].bool(),
        -1,
    ).max(dim=1).values
    batch_idx = torch.arange(tokenized["input_ids"].shape[0], device=device)
    last_logits = outputs.logits[batch_idx, last_indices]
    log_probs = F.log_softmax(last_logits, dim=-1)

    label_token_ids = build_label_token_ids(tokenizer)
    scores = torch.empty(
        (len(prompts), len(VALID_EMOTIONS)),
        dtype=log_probs.dtype,
        device=device,
    )
    for label_idx, emo in enumerate(VALID_EMOTIONS):
        candidate_ids = []
        for variant_ids in label_token_ids[emo]:
            candidate_ids.append(variant_ids[0])
        candidate_scores = torch.stack([log_probs[:, token_id] for token_id in candidate_ids], dim=1)
        scores[:, label_idx] = candidate_scores.max(dim=1).values
    return scores


def score_audio_residual(model, raw_audio_embs):
    if not hasattr(model, "audio_residual_head"):
        raise RuntimeError("model is missing audio_residual_head")
    device = next(model.audio_residual_head.parameters()).device
    return model.audio_residual_head(raw_audio_embs.to(device))


def baseline_scores_from_labels(labels, confidences, device):
    scores = torch.zeros(
        (len(labels), len(VALID_EMOTIONS)),
        device=device,
    )
    for idx, (label, confidence) in enumerate(zip(labels, confidences)):
        scores[
            idx,
            VALID_EMOTIONS.index(label),
        ] = 0.5 + 0.5 * float(confidence)
    return scores


def score_generation_label_tokens(step_logits, tokenizer):
    label_token_ids = build_label_token_ids(tokenizer)
    scores = torch.empty(
        (step_logits.shape[0], len(VALID_EMOTIONS)),
        dtype=step_logits.dtype,
        device=step_logits.device,
    )
    for label_idx, emotion in enumerate(VALID_EMOTIONS):
        token_ids = {
            variant_ids[0]
            for variant_ids in label_token_ids[emotion]
            if variant_ids
        }
        candidate_scores = torch.stack(
            [step_logits[:, token_id] for token_id in token_ids],
            dim=1,
        )
        scores[:, label_idx] = candidate_scores.max(dim=1).values
    return scores


def selective_residual_fusion(
    baseline_preds,
    text_scores,
    audio_scores,
    has_raw_audio,
):
    text_probs = torch.softmax(
        text_scores.float() / max(RESIDUAL_TEXT_TEMPERATURE, 1e-6),
        dim=-1,
    )
    audio_probs = torch.softmax(
        audio_scores.float() / max(RESIDUAL_AUDIO_TEMPERATURE, 1e-6),
        dim=-1,
    )
    baseline_indices = torch.tensor(
        [EMOTION_TO_ID.get(label, EMOTION_TO_ID["neutral"]) for label in baseline_preds],
        dtype=torch.long,
        device=text_probs.device,
    )
    batch_indices = torch.arange(len(baseline_preds), device=text_probs.device)
    text_conf = text_probs[batch_indices, baseline_indices]
    other_text_probs = text_probs.clone()
    other_text_probs[batch_indices, baseline_indices] = -1.0
    text_margin = text_conf - other_text_probs.max(dim=-1).values

    audio_top2 = audio_probs.topk(k=2, dim=-1)
    audio_conf = audio_top2.values[:, 0]
    audio_margin = audio_top2.values[:, 0] - audio_top2.values[:, 1]
    audio_indices = audio_top2.indices[:, 0]
    audio_advantage = (
        audio_conf - audio_probs[batch_indices, baseline_indices]
    )

    fused_scores = (
        torch.log(text_probs.clamp_min(1e-8))
        + float(RESIDUAL_FUSION_ALPHA)
        * torch.log(audio_probs.clamp_min(1e-8))
    )
    fused_indices = fused_scores.argmax(dim=-1)
    has_audio_tensor = torch.tensor(
        has_raw_audio,
        dtype=torch.bool,
        device=text_probs.device,
    )
    allowed_mask = torch.tensor(
        [
            VALID_EMOTIONS[int(index)] in RESIDUAL_ALLOWED_CLASSES
            for index in fused_indices
        ],
        dtype=torch.bool,
        device=text_probs.device,
    )
    apply_mask = (
        has_audio_tensor
        & (fused_indices != baseline_indices)
        & (fused_indices == audio_indices)
        & allowed_mask
        & (text_conf <= RESIDUAL_TEXT_CONF_THRESHOLD)
        & (text_margin <= RESIDUAL_TEXT_MARGIN_THRESHOLD)
        & (audio_conf >= RESIDUAL_AUDIO_CONF_THRESHOLD)
        & (audio_margin >= RESIDUAL_AUDIO_MARGIN_THRESHOLD)
        & (audio_advantage >= RESIDUAL_AUDIO_ADVANTAGE_THRESHOLD)
    )
    if RESIDUAL_FUSION_ALPHA <= 0:
        apply_mask = torch.zeros_like(apply_mask)
    final_indices = torch.where(apply_mask, fused_indices, baseline_indices)
    diagnostics = {
        "baseline_indices": baseline_indices,
        "final_indices": final_indices,
        "text_conf": text_conf,
        "text_margin": text_margin,
        "audio_indices": audio_indices,
        "audio_conf": audio_conf,
        "audio_margin": audio_margin,
        "audio_advantage": audio_advantage,
        "text_probs": text_probs,
        "audio_probs": audio_probs,
        "fused_indices": fused_indices,
        "applied": apply_mask,
    }
    return [VALID_EMOTIONS[int(index)] for index in final_indices], diagnostics


def load_model_and_tokenizer():
    adapter_text = "with LoRA adapter" if USE_LORA_ADAPTER else "without LoRA adapter"
    print(f"Loading 4-bit base model {adapter_text}...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    validate_adapter(BASE_MODEL_ID, LORA_ADAPTER_DIR)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    configure_tokenizer(tokenizer, BASE_MODEL_ID)
    tokenizer.padding_side = "left" 
    tokenizer.pad_token = tokenizer.eos_token

    base_model = load_causal_lm(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    if USE_LORA_ADAPTER:
        if not LORA_ADAPTER_DIR:
            raise ValueError("LORA_ADAPTER_DIR is required when USE_LORA_ADAPTER=True")
        model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_DIR)
    else:
        model = base_model
    if raw_audio_enabled():
        raw_modules_path = os.path.join(LORA_ADAPTER_DIR, RAW_AUDIO_MODULES_NAME)
        if not os.path.exists(raw_modules_path):
            raise FileNotFoundError(
                f"Raw audio is enabled but {raw_modules_path} was not found"
            )
        raw_payload = torch.load(raw_modules_path, map_location="cpu", weights_only=False)
        if face_audio_late_fusion_enabled() or bool(
            raw_payload.get("face_audio_late_fusion_mode", False)
        ):
            if "face_audio_late_fusion_head" not in raw_payload:
                raise RuntimeError(
                    "The selected checkpoint does not contain a "
                    "face_audio_late_fusion_head"
                )
            model.face_audio_late_fusion_head = (
                FaceValidatedAudioLateFusionHead(
                    audio_dim=int(raw_payload["audio_dim"]),
                    face_dim=int(raw_payload["face_dim"]),
                    num_classes=len(VALID_EMOTIONS),
                    bottleneck_dim=int(
                        raw_payload.get("bottleneck_dim", 256)
                    ),
                    gate_hidden_dim=int(
                        raw_payload.get("gate_hidden_dim", 64)
                    ),
                    gate_init=float(raw_payload.get("gate_init", 0.05)),
                )
            )
            model.face_audio_late_fusion_head.load_state_dict(
                raw_payload["face_audio_late_fusion_head"]
            )
            model.face_audio_late_fusion_head.to(get_primary_device(model))
            model.face_audio_late_fusion_mode = True
            model.face_audio_late_fusion_scale = float(
                raw_payload.get("fusion_scale", 1.0)
            )
        elif prompt_residual_enabled() or bool(
            raw_payload.get("prompt_residual_mode", False)
        ):
            use_face_validation = (
                face_validated_prompt_residual_enabled()
                or bool(
                    raw_payload.get(
                        "face_validated_prompt_residual",
                        False,
                    )
                )
            )
            if bool(raw_payload.get("vision_anchored_evidence_routing", False)):
                model.audio_prompt_residual_projector = (
                    VisionAnchoredEvidenceRouter(
                        **checkpoint_modalities(raw_payload),
                        audio_dim=int(raw_payload["audio_dim"]),
                        hidden_size=int(raw_payload["hidden_size"]),
                        bottleneck_dim=int(
                            raw_payload.get("bottleneck_dim", 256)
                        ),
                        gate_init=float(
                            raw_payload.get(
                                "face_validation_gate_init",
                                0.02,
                            )
                        ),
                        missing_face_gate=float(
                            raw_payload.get(
                                "face_validation_missing_gate",
                                0.0,
                            )
                        ),
                        face_dim=int(
                            raw_payload.get(
                                "face_dim",
                                raw_payload["hidden_size"],
                            )
                        ),
                    )
                )
            elif use_face_validation:
                model.audio_prompt_residual_projector = (
                    FaceValidatedDescriptionConditionedAudioResidualProjector(
                        audio_dim=int(raw_payload["audio_dim"]),
                        hidden_size=int(raw_payload["hidden_size"]),
                        bottleneck_dim=int(
                            raw_payload.get("bottleneck_dim", 256)
                        ),
                        gate_init=float(
                            raw_payload.get(
                                "face_validation_gate_init",
                                0.02,
                            )
                        ),
                        missing_face_gate=float(
                            raw_payload.get(
                                "face_validation_missing_gate",
                                0.0,
                            )
                        ),
                        face_dim=int(
                            raw_payload.get(
                                "face_dim",
                                raw_payload["hidden_size"],
                            )
                        ),
                    )
                )
            else:
                model.audio_prompt_residual_projector = (
                    DescriptionConditionedAudioResidualProjector(
                        audio_dim=int(raw_payload["audio_dim"]),
                        hidden_size=int(raw_payload["hidden_size"]),
                        bottleneck_dim=int(
                            raw_payload.get("bottleneck_dim", 256)
                        ),
                        gate_init=float(raw_payload.get("gate_init", 0.02)),
                    )
                )
            model.audio_prompt_residual_projector.load_state_dict(
                raw_payload["audio_prompt_residual_projector"]
            )
            model.audio_prompt_residual_projector.to(get_primary_device(model))
            model.raw_audio_prompt_residual_mode = True
            model.face_validated_prompt_residual_mode = use_face_validation
            model.vision_anchored_evidence_routing = bool(
                raw_payload.get("vision_anchored_evidence_routing", False)
            )
        elif residual_fusion_enabled() or bool(raw_payload.get("residual_mode", False)):
            model.audio_residual_head = AudioResidualFusionHead(
                audio_dim=int(raw_payload["audio_dim"]),
                num_classes=len(VALID_EMOTIONS),
                bottleneck_dim=int(raw_payload.get("bottleneck_dim", 256)),
                use_gate=bool(raw_payload.get("use_gate", False)),
                gate_init=float(raw_payload.get("gate_init", 0.05)),
            )
            model.audio_residual_head.load_state_dict(raw_payload["audio_residual_head"])
            model.audio_residual_head.to(get_primary_device(model))
            model.audio_residual_alpha = float(raw_payload.get("residual_alpha", RESIDUAL_FUSION_ALPHA))
        else:
            model.audio_projector = AudioPrefixProjector(
                audio_dim=int(raw_payload["audio_dim"]),
                hidden_size=int(raw_payload["hidden_size"]),
                num_audio_tokens=int(raw_payload["num_audio_tokens"]),
                bottleneck_dim=raw_payload.get("bottleneck_dim"),
                use_gate=bool(raw_payload.get("use_gate", False)),
                gate_init=float(raw_payload.get("gate_init", 0.05)),
            )
            model.audio_projector.load_state_dict(raw_payload["audio_projector"])
            model.audio_projector.to(get_primary_device(model))
    model.eval()
    return tokenizer, model


def generate_predictions(tokenizer, model, prompts, metadata=None):
    contrastive = VisualContrastiveConfig.from_env(dataset='meld')
    router = getattr(model, "audio_prompt_residual_projector", None)
    if isinstance(router, VisionAnchoredEvidenceRouter):
        print(f"Router anchor={router.anchor_modality}; contrast modality={contrast_modality(router)}; contrast enabled={contrastive.enabled}")
    if contrastive.enabled:
        if residual_fusion_enabled() or face_audio_late_fusion_enabled():
            raise ValueError('VCD supports VAER prompt residual only')
        if contrastive.mode == "labels":
            return visual_contrastive_predictions(
                tokenizer, model, prompts, metadata, VALID_EMOTIONS, config=contrastive,
                pool_descriptions=pool_audio_descriptions, build_spans=build_evidence_spans,
                render_prompt=lambda tok, p: apply_generation_chat_template(tok, [{'role': 'user', 'content': p}]),
                scale=PROMPT_RESIDUAL_SCALE,
            )
        print(f"Token-wise {contrast_modality(model.audio_prompt_residual_projector)} contrast: alpha={contrastive.alpha}, beta={contrastive.beta}, adaptive_alpha={contrastive.adaptive_alpha}, js_thresholds=({contrastive.js_low}, {contrastive.js_high}); alpha=0 uses original generation")
    print("Running inference on the test set...")
    
    all_preds = []
    use_raw_audio = raw_audio_enabled()
    use_residual_fusion = residual_fusion_enabled()
    use_prompt_residual = prompt_residual_enabled() or bool(
        getattr(model, "raw_audio_prompt_residual_mode", False)
    )
    use_face_audio_late_fusion = (
        face_audio_late_fusion_enabled()
        or bool(getattr(model, "face_audio_late_fusion_mode", False))
    )
    use_face_validation = use_prompt_residual and (
        face_validated_prompt_residual_enabled()
        or bool(
            getattr(model, "face_validated_prompt_residual_mode", False)
        )
    )
    use_evidence_routing = use_prompt_residual and bool(
        getattr(model, "vision_anchored_evidence_routing", False)
    )
    bypass_prompt_residual = use_prompt_residual and PROMPT_RESIDUAL_SCALE == 0.0
    if use_prompt_residual and use_residual_fusion:
        raise ValueError(
            "Prompt residual and late residual fusion cannot be enabled together"
        )
    if use_face_audio_late_fusion and (
        use_prompt_residual or use_residual_fusion
    ):
        raise ValueError(
            "Face-audio late fusion cannot be combined with prompt residual "
            "or residual fusion"
        )
    device = get_primary_device(model)
    residual_applied = 0
    prompt_residual_norms = []
    face_validation_gates = []
    late_class_gates = []
    late_gold_class_gates = []
    eval_batch_size = int(
        os.environ.get(
            "MELD_RESIDUAL_EVAL_BATCH_SIZE" if use_residual_fusion else "MELD_EVAL_BATCH_SIZE",
            "2" if use_residual_fusion else str(BATCH_SIZE),
        )
    )
    
    with torch.no_grad():
        for i in tqdm(range(0, len(prompts), eval_batch_size), desc="Testing"):
            batch_prompts = prompts[i:i+eval_batch_size]
            batch_metadata = metadata[i:i+eval_batch_size] if metadata is not None else None

            chat_prompts = []
            for p in batch_prompts:
                messages = [{"role": "user", "content": p}]
                chat_text = apply_generation_chat_template(tokenizer, messages)
                chat_prompts.append(chat_text)
                
            inputs = tokenizer(chat_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024, **chat_tokenizer_kwargs(tokenizer))
            inputs = move_batch_to_device(inputs, device)
            token_kwargs = token_contrastive_kwargs(
                model, tokenizer, batch_prompts, batch_metadata, inputs['input_ids'].shape[1],
                config=contrastive, pool_descriptions=pool_audio_descriptions,
                build_spans=build_evidence_spans, render_prompt=lambda tok, p: apply_generation_chat_template(tok, [{'role': 'user', 'content': p}]),
                scale=PROMPT_RESIDUAL_SCALE,
                labels=VALID_EMOTIONS,
            )

            generation_kwargs = {
                "max_new_tokens": MAX_NEW_TOKENS,
                "do_sample": False,
                "pad_token_id": tokenizer.eos_token_id,
            }
            generation_kwargs.update(token_kwargs)
            if use_residual_fusion:
                generation_kwargs.update(
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            if bypass_prompt_residual:
                if batch_metadata is not None:
                    projector = model.audio_prompt_residual_projector
                    learned_gate = 0.0
                    if hasattr(projector, "gate_logit"):
                        learned_gate = float(
                            torch.sigmoid(projector.gate_logit.detach()).cpu()
                        )
                    for item in batch_metadata:
                        item["Prompt_Residual_Norm"] = 0.0
                        item["Prompt_Residual_Gate"] = round(learned_gate, 6)
                        item["Prompt_Residual_Scale"] = 0.0
                generation_result = model.generate(
                    **inputs,
                    **generation_kwargs,
                )
                input_length = inputs["input_ids"].shape[1]
            elif (
                use_raw_audio
                and not use_residual_fusion
                and not use_face_audio_late_fusion
            ):
                if batch_metadata is None or "raw_audio_emb" not in batch_metadata[0]:
                    raise RuntimeError("Raw audio metadata is missing for evaluation")
                raw_audio_emb = torch.stack(
                    [
                        torch.tensor(item["raw_audio_emb"], dtype=torch.float32)
                        for item in batch_metadata
                    ]
                ).to(device)
                has_raw_audio = [bool(item.get("has_raw_audio", False)) for item in batch_metadata]
                if use_prompt_residual:
                    descriptions = [
                        item.get("audio_desc", "Normal speech.")
                        for item in batch_metadata
                    ]
                    description_emb = pool_audio_descriptions(
                        model,
                        tokenizer,
                        descriptions,
                    )
                    projector = model.audio_prompt_residual_projector
                    projector_device = next(projector.parameters()).device
                    routed_evidence = None
                    if use_face_validation:
                        if "face_emb" in batch_metadata[0]:
                            face_emb = torch.stack(
                                [
                                    torch.tensor(
                                        item.get(
                                            "face_gate_emb",
                                            item["face_emb"],
                                        ),
                                        dtype=torch.float32,
                                    )
                                    for item in batch_metadata
                                ]
                            ).to(projector_device)
                        else:
                            face_descriptions = [
                                item.get(
                                    "face_gate_desc",
                                    item.get(
                                        "face_desc",
                                        "No facial movement detected.",
                                    ),
                                )
                                for item in batch_metadata
                            ]
                            face_emb = pool_audio_descriptions(
                                model,
                                tokenizer,
                                face_descriptions,
                            )
                        has_face_evidence = [
                            bool(
                                item.get(
                                    "face_gate_has_evidence",
                                    item.get("has_face_evidence", False),
                                )
                            )
                            for item in batch_metadata
                        ]
                        if use_evidence_routing:
                            routed_evidence = projector(
                                raw_audio_emb.to(projector_device),
                                description_emb.to(projector_device),
                                face_emb.to(projector_device),
                                has_face=has_face_evidence,
                                **router_inputs(projector, model, inputs["input_ids"], build_evidence_spans(tokenizer, inputs["input_ids"]), has_raw_audio),
                            )
                            residual_delta = routed_evidence["audio_delta"]
                            sample_gates = routed_evidence["audio_gate"]
                        else:
                            residual_delta, _, _, sample_gates = projector(
                                raw_audio_emb.to(projector_device),
                                description_emb.to(projector_device),
                                face_emb.to(projector_device),
                                has_face=has_face_evidence,
                            )
                        face_validation_gates.extend(
                            sample_gates.float().cpu().tolist()
                        )
                    else:
                        residual_delta, _, _ = projector(
                            raw_audio_emb.to(projector_device),
                            description_emb.to(projector_device),
                        )
                        sample_gates = torch.full(
                            (residual_delta.shape[0],),
                            float(
                                torch.sigmoid(
                                    projector.gate_logit.detach()
                                ).cpu()
                            ),
                            device=residual_delta.device,
                        )
                    residual_delta = residual_delta * PROMPT_RESIDUAL_SCALE
                    has_audio_tensor = torch.tensor(
                        has_raw_audio,
                        dtype=torch.bool,
                        device=residual_delta.device,
                    )
                    delta_norms = residual_delta.float().norm(dim=-1)
                    delta_norms = torch.where(
                        has_audio_tensor,
                        delta_norms,
                        torch.zeros_like(delta_norms),
                    )
                    prompt_residual_norms.extend(delta_norms.cpu().tolist())
                    for row_index, item in enumerate(batch_metadata):
                        item["Prompt_Residual_Norm"] = round(
                            float(delta_norms[row_index]),
                            6,
                        )
                        item["Prompt_Residual_Gate"] = round(
                            float(sample_gates[row_index]),
                            6,
                        )
                        item["Prompt_Residual_Scale"] = PROMPT_RESIDUAL_SCALE
                    vocal_marker_ids = tokenizer.encode(
                        "[Vocal Tone]:",
                        add_special_tokens=False,
                    )
                    dialogue_marker_ids = tokenizer.encode(
                        "[Current Dialogue]:",
                        add_special_tokens=False,
                    )
                    vocal_spans = find_bounded_content_spans(
                        inputs["input_ids"],
                        vocal_marker_ids,
                        dialogue_marker_ids,
                    )
                    text_embeds = model.get_input_embeddings()(
                        inputs["input_ids"]
                    )
                    if routed_evidence is not None:
                        route_gates = routed_evidence["route_gates"].float().cpu()
                        for row_index, item in enumerate(batch_metadata):
                            item["Visual_Route_Gate"] = round(
                                float(route_gates[row_index, 0]),
                                6,
                            )
                            item["Text_Route_Gate"] = round(
                                float(route_gates[row_index, 1]),
                                6,
                            )
                            item["Audio_Route_Gate"] = round(
                                float(route_gates[row_index, 2]),
                                6,
                            )
                        fused_embeds = add_evidence_to_spans(
                            text_embeds,
                            {
                                "visual": routed_evidence["visual_delta"]
                                * PROMPT_RESIDUAL_SCALE,
                                "text": routed_evidence["text_delta"]
                                * PROMPT_RESIDUAL_SCALE,
                                "audio": routed_evidence["audio_delta"]
                                * PROMPT_RESIDUAL_SCALE,
                            },
                            build_evidence_spans(tokenizer, inputs["input_ids"]),
                            has_audio=has_raw_audio,
                            has_face=has_face_evidence,
                            **injection_kwargs(projector),
                            diagnostic_rows=batch_metadata if diagnostics_enabled() else None,
                            diagnostic_gates=routed_evidence["route_gates"],
                            diagnostic_attention_mask=inputs["attention_mask"],
                        )
                    else:
                        fused_embeds = add_residual_to_spans(
                            text_embeds,
                            residual_delta,
                            vocal_spans,
                            has_audio=has_raw_audio,
                        )
                    prefixed_inputs = {
                        "inputs_embeds": tag_embeddings(fused_embeds, inputs["input_ids"]),
                        "attention_mask": inputs["attention_mask"],
                    }
                    generation_input_ids = inputs["input_ids"]
                else:
                    prefixed_inputs, prefix_len = prepend_audio_prefix(
                        model,
                        inputs["input_ids"],
                        inputs["attention_mask"],
                        None,
                        raw_audio_emb,
                        has_raw_audio,
                    )
                    prefix_ids = torch.full(
                        (inputs["input_ids"].shape[0], prefix_len),
                        tokenizer.pad_token_id,
                        dtype=inputs["input_ids"].dtype,
                        device=inputs["input_ids"].device,
                    )
                    generation_input_ids = torch.cat(
                        [prefix_ids, inputs["input_ids"]],
                        dim=1,
                    )
                generation_result = model.generate(
                    input_ids=generation_input_ids,
                    inputs_embeds=prefixed_inputs["inputs_embeds"],
                    attention_mask=prefixed_inputs["attention_mask"],
                    **generation_kwargs,
                )
                input_length = generation_input_ids.shape[1]
            else:
                generation_result = model.generate(
                    **inputs,
                    **generation_kwargs,
                )
                input_length = inputs['input_ids'].shape[1]
            outputs = (
                generation_result.sequences
                if use_residual_fusion
                else generation_result
            )
            generated_tokens = outputs[:, input_length:]
            
            decoded_outputs = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            baseline_preds = [parse_emotion(out_text) for out_text in decoded_outputs]

            if use_face_audio_late_fusion:
                if batch_metadata is None:
                    raise RuntimeError(
                        "Metadata is required for face-audio late fusion"
                    )
                if (
                    "raw_audio_emb" not in batch_metadata[0]
                    or "face_emb" not in batch_metadata[0]
                ):
                    raise RuntimeError(
                        "Raw audio or direct face embeddings are missing"
                    )
                text_scores = score_text_emotions_fast(
                    model,
                    tokenizer,
                    batch_prompts,
                )
                text_prob = F.softmax(text_scores.float(), dim=-1)
                text_conf = text_prob.max(dim=-1).values.to(device)
                baseline_scores = baseline_scores_from_labels(
                    baseline_preds,
                    text_conf,
                    device,
                )
                raw_audio_emb = torch.stack(
                    [
                        torch.tensor(
                            item["raw_audio_emb"],
                            dtype=torch.float32,
                        )
                        for item in batch_metadata
                    ]
                ).to(device)
                face_emb = torch.stack(
                    [
                        torch.tensor(
                            item.get("face_gate_emb", item["face_emb"]),
                            dtype=torch.float32,
                        )
                        for item in batch_metadata
                    ]
                ).to(device)
                has_audio = [
                    bool(item.get("has_raw_audio", False))
                    for item in batch_metadata
                ]
                has_face = [
                    bool(item.get("has_direct_face", False))
                    for item in batch_metadata
                ]
                late_head = model.face_audio_late_fusion_head
                late_device = next(late_head.parameters()).device
                late_outputs = late_head(
                    raw_audio_emb.to(late_device),
                    face_emb.to(late_device),
                    baseline_scores.to(late_device),
                    has_audio=has_audio,
                    has_face=has_face,
                    fusion_scale=FACE_AUDIO_LATE_FUSION_SCALE,
                )
                class_gates = late_outputs["class_gate"].float().cpu()
                late_class_gates.extend(class_gates.flatten().tolist())
                for row_index, item in enumerate(batch_metadata):
                    item["Face_Audio_Gate_Mean"] = round(
                        float(class_gates[row_index].mean()),
                        6,
                    )
                    item["Face_Audio_Gate_Max"] = round(
                        float(class_gates[row_index].max()),
                        6,
                    )
                    item["Face_Audio_Late_Scale"] = (
                        FACE_AUDIO_LATE_FUSION_SCALE
                    )
                    true_label = item.get("True_Label")
                    if true_label in VALID_EMOTIONS:
                        gold_gate = class_gates[
                            row_index,
                            VALID_EMOTIONS.index(true_label),
                        ]
                        late_gold_class_gates.append(float(gold_gate))
                        item["Face_Audio_Gold_Gate"] = round(
                            float(gold_gate),
                            6,
                        )
                    audio_index = int(
                        late_outputs["audio_logits"][row_index]
                        .argmax()
                        .item()
                    )
                    face_index = int(
                        late_outputs["face_logits"][row_index]
                        .argmax()
                        .item()
                    )
                    item["Audio_Head_Pred"] = VALID_EMOTIONS[audio_index]
                    item["Face_Head_Pred"] = VALID_EMOTIONS[face_index]
                if FACE_AUDIO_LATE_FUSION_SCALE != 0.0:
                    pred_indices = (
                        late_outputs["fused_logits"].argmax(dim=-1).tolist()
                    )
                    baseline_preds = [
                        VALID_EMOTIONS[index] for index in pred_indices
                    ]
            elif use_residual_fusion:
                if batch_metadata is None or "raw_audio_emb" not in batch_metadata[0]:
                    raise RuntimeError("Raw audio metadata is missing for residual fusion evaluation")
                if RESIDUAL_EXACT_TEXT_SCORING:
                    text_scores = score_text_emotions_exact(model, tokenizer, batch_prompts)
                else:
                    if not generation_result.scores:
                        raise RuntimeError("Generation did not return token scores")
                    text_scores = score_generation_label_tokens(
                        generation_result.scores[0],
                        tokenizer,
                    )
                raw_audio_emb = torch.stack(
                    [
                        torch.tensor(item["raw_audio_emb"], dtype=torch.float32)
                        for item in batch_metadata
                    ]
                ).to(device)
                audio_scores = score_audio_residual(model, raw_audio_emb)
                has_raw_audio = [
                    bool(item.get("has_raw_audio", False))
                    for item in batch_metadata
                ]
                baseline_preds, diagnostics = selective_residual_fusion(
                    baseline_preds,
                    text_scores,
                    audio_scores,
                    has_raw_audio,
                )
                residual_applied += int(diagnostics["applied"].sum().item())
                for row_idx, item in enumerate(batch_metadata):
                    item["Baseline_Pred"] = VALID_EMOTIONS[
                        int(diagnostics["baseline_indices"][row_idx])
                    ]
                    item["Text_Confidence"] = round(
                        float(diagnostics["text_conf"][row_idx]), 6
                    )
                    item["Text_Margin"] = round(
                        float(diagnostics["text_margin"][row_idx]), 6
                    )
                    item["Audio_Pred"] = VALID_EMOTIONS[
                        int(diagnostics["audio_indices"][row_idx])
                    ]
                    item["Audio_Confidence"] = round(
                        float(diagnostics["audio_conf"][row_idx]), 6
                    )
                    item["Audio_Margin"] = round(
                        float(diagnostics["audio_margin"][row_idx]), 6
                    )
                    item["Audio_Advantage"] = round(
                        float(diagnostics["audio_advantage"][row_idx]), 6
                    )
                    item["Residual_Candidate"] = VALID_EMOTIONS[
                        int(diagnostics["fused_indices"][row_idx])
                    ]
                    item["Residual_Applied"] = bool(
                        diagnostics["applied"][row_idx].item()
                    )
                    for label_idx, emotion in enumerate(VALID_EMOTIONS):
                        item[f"Text_Prob_{emotion}"] = round(
                            float(diagnostics["text_probs"][row_idx, label_idx]),
                            6,
                        )
                        item[f"Audio_Prob_{emotion}"] = round(
                            float(diagnostics["audio_probs"][row_idx, label_idx]),
                            6,
                        )
            
            all_preds.extend(baseline_preds)
    if use_residual_fusion:
        print(
            f"Selective late fusion applied to {residual_applied}/{len(prompts)} "
            f"samples ({residual_applied / max(len(prompts), 1):.2%})."
        )
    if use_prompt_residual and prompt_residual_norms:
        norms = torch.tensor(prompt_residual_norms)
        print(
            "Prompt residual norm: "
            f"mean={norms.mean().item():.6f}, "
            f"max={norms.max().item():.6f}"
        )
    if use_face_validation and face_validation_gates:
        gates = torch.tensor(face_validation_gates)
        print(
            "Face validation gate: "
            f"mean={gates.mean().item():.6f}, "
            f"min={gates.min().item():.6f}, "
            f"max={gates.max().item():.6f}, "
            f"active={(gates > 0.01).float().mean().item():.2%}"
        )
    if use_face_audio_late_fusion and late_class_gates:
        gates = torch.tensor(late_class_gates)
        print(
            "Face-audio class gate: "
            f"mean={gates.mean().item():.6f}, "
            f"min={gates.min().item():.6f}, "
            f"max={gates.max().item():.6f}"
        )
        if late_gold_class_gates:
            gold_gates = torch.tensor(late_gold_class_gates)
            print(
                "Face-audio gold-class gate: "
                f"mean={gold_gates.mean().item():.6f}, "
                f"max={gold_gates.max().item():.6f}"
            )
    return all_preds


def report_and_save(true_labels, all_preds, metadata):
    report_contrastive_comparison(metadata, true_labels, all_preds, VALID_EMOTIONS)
    print("\n" + "="*50)
    print("MELD Test Set Evaluation Results")
    print("="*50)
    
    overall_acc = accuracy_score(true_labels, all_preds)
    weighted_f1 = f1_score(true_labels, all_preds, average='weighted', labels=VALID_EMOTIONS)
    
    print(f"Overall Accuracy:  {overall_acc:.5%}")
    print(f"Weighted F1-Score: {weighted_f1:.5f}\n")
    
    print("Detailed Classification Report:")
    report = classification_report(
        true_labels,
        all_preds,
        target_names=VALID_EMOTIONS,
        labels=VALID_EMOTIONS,
        zero_division=0,
        digits=5,
    )
    print(report)
    
    for i, meta in enumerate(metadata):
        meta['Pred_Label'] = all_preds[i]
        
    save_metadata = []
    for meta in metadata:
        clean_meta = dict(meta)
        clean_meta.pop("raw_audio_emb", None)
        clean_meta.pop("face_emb", None)
        clean_meta.pop("face_gate_emb", None)
        save_metadata.append(clean_meta)
    results_df = pd.DataFrame(save_metadata)
    results_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Detailed predictions saved to: {OUTPUT_CSV}")
    return {
        "accuracy": overall_acc,
        "weighted_f1": weighted_f1,
        "output_csv": OUTPUT_CSV,
    }


def evaluate_loaded_model(tokenizer, model):
    ensure_output_dirs()

    print("Loading and processing the test set...")
    active_prompt_residual = prompt_residual_enabled() or bool(
        getattr(model, "raw_audio_prompt_residual_mode", False)
    )
    active_face_validation = active_prompt_residual and (
        face_validated_prompt_residual_enabled()
        or bool(
            getattr(model, "face_validated_prompt_residual_mode", False)
        )
    )
    active_face_audio_late_fusion = (
        face_audio_late_fusion_enabled()
        or bool(getattr(model, "face_audio_late_fusion_mode", False))
    )
    prompts, true_labels, metadata = build_test_prompts(
        TEST_CSV,
        TEST_FACE_JSON,
        TEST_AUDIO_JSON,
        require_prompt_residual_cues=active_prompt_residual,
        require_face_validation=(
            active_face_validation or active_face_audio_late_fusion
        ),
    )
    if SHUFFLE_FACE_VALIDATION:
        rng = random.Random(SHUFFLE_FACE_VALIDATION_SEED)
        if metadata and "face_emb" in metadata[0]:
            shuffled_face_evidence = [
                (
                    item["face_emb"],
                    bool(
                        item.get(
                            "has_direct_face",
                            item.get("has_face_evidence", False),
                        )
                    ),
                )
                for item in metadata
            ]
            rng.shuffle(shuffled_face_evidence)
            for item, (shuffled_embedding, shuffled_has_face) in zip(
                metadata,
                shuffled_face_evidence,
            ):
                item["face_gate_emb"] = shuffled_embedding
                item["face_gate_has_evidence"] = shuffled_has_face
                if active_face_audio_late_fusion:
                    item["has_direct_face"] = shuffled_has_face
        else:
            shuffled_face_descriptions = [
                item.get("face_desc", "No facial movement detected.")
                for item in metadata
            ]
            rng.shuffle(shuffled_face_descriptions)
            for item, shuffled_description in zip(
                metadata,
                shuffled_face_descriptions,
            ):
                item["face_gate_desc"] = shuffled_description
        print(
            "Face-validation evidence shuffled for gate ablation: "
            f"seed={SHUFFLE_FACE_VALIDATION_SEED}"
        )
    from common.eval_sharding import select_shard
    shard_batch = int(os.environ.get('MELD_EVAL_BATCH_SIZE', str(BATCH_SIZE)))
    contrast_config = VisualContrastiveConfig.from_env(dataset='meld')
    if contrast_config.enabled and contrast_config.mode == 'labels':
        shard_batch = contrast_config.batch_size
    prompts, true_labels, metadata = select_shard(prompts, true_labels, metadata, shard_batch)
    print("================ Prompt Preview ================")
    print(prompts[0])
    if len(prompts) > 5:
        print(prompts[5])
    print("=================================================")
    all_preds = generate_predictions(tokenizer, model, prompts, metadata)
    return report_and_save(true_labels, all_preds, metadata)


def main():
    print(f"Context turns: {CONTEXT_TURNS}")
    print(f"Test face cues: {TEST_FACE_JSON}")
    print(f"Test audio cues: {TEST_AUDIO_JSON}")
    print(f"Raw audio enabled: {raw_audio_enabled()}")
    tokenizer, model = load_model_and_tokenizer()
    print(f"Residual fusion enabled: {residual_fusion_enabled()}")
    active_prompt_residual = prompt_residual_enabled() or bool(
        getattr(model, "raw_audio_prompt_residual_mode", False)
    )
    print(f"Prompt residual enabled: {active_prompt_residual}")
    if active_prompt_residual:
        print(f"Prompt residual inference scale: {PROMPT_RESIDUAL_SCALE}")
        print(
            "Face-validated prompt residual requested: "
            f"{face_validated_prompt_residual_enabled()}"
        )
    if face_audio_late_fusion_enabled():
        print("Face-audio late fusion requested: True")
        print(
            "Face-audio late-fusion scale: "
            f"{FACE_AUDIO_LATE_FUSION_SCALE}"
        )
    if residual_fusion_enabled():
        print(f"Residual alpha: {RESIDUAL_FUSION_ALPHA}")
        print(f"Residual text confidence threshold: {RESIDUAL_TEXT_CONF_THRESHOLD}")
        print(f"Residual text margin threshold: {RESIDUAL_TEXT_MARGIN_THRESHOLD}")
        print(f"Residual audio confidence threshold: {RESIDUAL_AUDIO_CONF_THRESHOLD}")
        print(f"Residual audio margin threshold: {RESIDUAL_AUDIO_MARGIN_THRESHOLD}")
        print(f"Residual audio advantage threshold: {RESIDUAL_AUDIO_ADVANTAGE_THRESHOLD}")
        print(f"Residual allowed classes: {sorted(RESIDUAL_ALLOWED_CLASSES)}")
    if residual_fusion_enabled() and not raw_audio_enabled():
        raise ValueError("MELD_RAW_AUDIO_RESIDUAL_FUSION=1 requires NEWWORK_ENABLE_RAW_AUDIO=1")
    if prompt_residual_enabled() and not raw_audio_enabled():
        raise ValueError(
            "MELD_RAW_AUDIO_PROMPT_RESIDUAL=1 requires NEWWORK_ENABLE_RAW_AUDIO=1"
        )
    if (
        face_validated_prompt_residual_enabled()
        and not prompt_residual_enabled()
    ):
        raise ValueError(
            "MELD_FACE_VALIDATED_PROMPT_RESIDUAL=1 requires "
            "MELD_RAW_AUDIO_PROMPT_RESIDUAL=1"
        )
    if active_prompt_residual and residual_fusion_enabled():
        raise ValueError(
            "Prompt residual and late residual fusion cannot be enabled together"
        )
    if face_audio_late_fusion_enabled() and not raw_audio_enabled():
        raise ValueError(
            "MELD_FACE_AUDIO_LATE_FUSION=1 requires "
            "NEWWORK_ENABLE_RAW_AUDIO=1"
        )
    if face_audio_late_fusion_enabled() and (
        active_prompt_residual or residual_fusion_enabled()
    ):
        raise ValueError(
            "Face-audio late fusion cannot be combined with prompt residual "
            "or residual fusion"
        )
    evaluate_loaded_model(tokenizer, model)

if __name__ == "__main__":
    main()
