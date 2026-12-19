from common.vaer_diagnostics import diagnostics_enabled
from common.visual_contrastive_generation import token_contrastive_kwargs
from common.visual_contrastive import VisualContrastiveConfig, visual_contrastive_predictions, report_contrastive_comparison
import os
import random
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUNDLED_IEMOCAP_ASSETS = os.path.join(PROJECT_ROOT, "assets", "iemocap")
IEMOCAP_ASSET_ROOT = os.environ.get("IEMOCAP_ASSET_ROOT", PROJECT_ROOT)
os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", os.path.join(PROJECT_ROOT, "hf_cache")))
os.environ.setdefault("TRANSFORMERS_CACHE", os.environ["HF_HOME"])
import json
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import PeftModel
from common.model_loading import resolve_device_map, load_causal_lm
from common.models import apply_generation_chat_template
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
from VACE_MELD.project_paths import AUDIO_EMBEDDINGS_ROOT, resolve_adapter, variant_name

BASE_MODEL_ID    = base_model("iemocap")
CLASS_MODE       = 6
TEST_SESSION     = os.environ.get("IEMOCAP_TEST_SESSION", "Ses05")
TEST_CSV         = os.environ.get("IEMOCAP_TIMELINE_CSV", os.path.join(BUNDLED_IEMOCAP_ASSETS, "iemocap_full_timeline.csv"))
TEST_FACE_JSON   = os.environ.get("IEMOCAP_TEST_FACE_JSON", os.path.join(BUNDLED_IEMOCAP_ASSETS, "fold5_test_face.json"))
TEST_AUDIO_JSON  = os.environ.get("IEMOCAP_TEST_AUDIO_JSON", os.path.join(BUNDLED_IEMOCAP_ASSETS, "fold5_test_audio.json"))
RAW_AUDIO_ENV = "IEMOCAP_ENABLE_RAW_AUDIO"
RAW_AUDIO_RESIDUAL_ENV = "IEMOCAP_RAW_AUDIO_RESIDUAL_FUSION"
RAW_AUDIO_PROMPT_RESIDUAL_ENV = "IEMOCAP_RAW_AUDIO_PROMPT_RESIDUAL"
FACE_VALIDATED_PROMPT_RESIDUAL_ENV = "IEMOCAP_FACE_VALIDATED_PROMPT_RESIDUAL"
FACE_AUDIO_LATE_FUSION_ENV = "IEMOCAP_FACE_AUDIO_LATE_FUSION"
RAW_AUDIO_MODULES_NAME = "raw_audio_modules.pt"
RAW_AUDIO_TOKENS = int(os.environ.get("IEMOCAP_RAW_AUDIO_TOKENS", "4"))
RAW_AUDIO_BOTTLENECK_DIM = int(os.environ.get("IEMOCAP_RAW_AUDIO_BOTTLENECK_DIM", "512"))
RAW_AUDIO_USE_GATE = parse_bool_env(os.environ.get("IEMOCAP_RAW_AUDIO_USE_GATE"), default=False)
RAW_AUDIO_GATE_INIT = float(os.environ.get("IEMOCAP_RAW_AUDIO_GATE_INIT", "0.05"))
RESIDUAL_FUSION_ALPHA = float(os.environ.get("IEMOCAP_RAW_AUDIO_RESIDUAL_ALPHA", "0.05"))
RESIDUAL_TEXT_CONF_THRESHOLD = float(
    os.environ.get("IEMOCAP_RAW_AUDIO_RESIDUAL_TEXT_CONF_THRESHOLD", "0.75")
)
RESIDUAL_EXACT_TEXT_SCORING = parse_bool_env(
    os.environ.get("IEMOCAP_RESIDUAL_EXACT_TEXT_SCORING"),
    default=False,
)
PROMPT_RESIDUAL_SCALE = float(
    os.environ.get("IEMOCAP_RAW_AUDIO_PROMPT_SCALE", "1.0")
)
FACE_AUDIO_LATE_FUSION_SCALE = float(
    os.environ.get("IEMOCAP_FACE_AUDIO_LATE_FUSION_SCALE", "1.0")
)
PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE = float(
    os.environ.get("IEMOCAP_PROMPT_RESIDUAL_TEST_MIN_AUDIO_COVERAGE", "0.90")
)
SHUFFLE_FACE_VALIDATION = parse_bool_env(
    os.environ.get("IEMOCAP_SHUFFLE_FACE_VALIDATION"),
    default=False,
)
SHUFFLE_FACE_VALIDATION_SEED = int(
    os.environ.get("IEMOCAP_SHUFFLE_FACE_VALIDATION_SEED", "42")
)
OPENSMILE_TEST_AUDIO_EMB_PATH = (
    AUDIO_EMBEDDINGS_ROOT / "iemocap_test_opensmile_1582.pt"
)
WAVLM_TEST_AUDIO_EMB_PATH = (
    AUDIO_EMBEDDINGS_ROOT
    / "iemocap_test_microsoft_wavlm_base_plus_late4.pt"
)
DEFAULT_TEST_AUDIO_EMB_PATH = (
    OPENSMILE_TEST_AUDIO_EMB_PATH
    if OPENSMILE_TEST_AUDIO_EMB_PATH.exists()
    else WAVLM_TEST_AUDIO_EMB_PATH
)
TEST_RAW_AUDIO_EMB_PATH = os.environ.get(
    "IEMOCAP_TEST_RAW_AUDIO_EMB_PATH",
    str(DEFAULT_TEST_AUDIO_EMB_PATH),
)
TEST_FACE_EMB_PATH = os.environ.get(
    "IEMOCAP_TEST_FACE_EMB_PATH",
    os.path.join(
        PROJECT_ROOT,
        "artifacts",
        "face_embeddings",
        "iemocap_test_visual_342.pt",
    ),
)
OUTPUT_CSV       = os.environ.get("IEMOCAP_OUTPUT_CSV", os.path.join(PROJECT_ROOT, "outputs/predictions/fold5_multimodal_predictions.csv"))

EMO_MAPPING = {
    4: {'neu': 'neutral', 'hap': 'joy', 'exc': 'joy',     'sad': 'sadness', 'ang': 'anger'},
    6: {'neu': 'neutral', 'hap': 'joy', 'exc': 'excited', 'sad': 'sadness', 'ang': 'anger', 'fru': 'frustrated'}
}
VALID_EMOTIONS = sorted(set(EMO_MAPPING[CLASS_MODE].values()))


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
    base_name = f"iemocap_scl_{CLASS_MODE}class_{TEST_SESSION}"
    if raw_audio_enabled():
        base_name += "_raw_audio"
        if prompt_residual_enabled():
            base_name += "_prompt_residual"
            if face_validated_prompt_residual_enabled():
                base_name += "_face_validated"
        elif face_audio_late_fusion_enabled():
            base_name += "_face_audio_late_fusion"
        elif residual_fusion_enabled():
            base_name += "_residual"
        if RAW_AUDIO_USE_GATE:
            base_name += "_gated"
    return variant_name(base_name)


LORA_ADAPTER_DIR = os.environ.get(
    "IEMOCAP_ADAPTER_DIR",
    os.path.join(PROJECT_ROOT, "artifacts/adapters", default_adapter_name()),
)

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

def build_test_prompts(csv_path, face_json_path, audio_json_path):
   
    df = pd.read_csv(csv_path)
    df = df.reset_index(drop=True)

    current_map   = EMO_MAPPING[CLASS_MODE]
    valid_emo_str = ", ".join(VALID_EMOTIONS)

    face_descs  = load_normalized_json(face_json_path)
    audio_descs = load_normalized_json(audio_json_path)
    raw_audio_embeddings = None
    raw_audio_dim = None
    face_embeddings = None
    face_dim = None
    if raw_audio_enabled():
        raw_audio_embeddings, raw_audio_dim, _ = load_audio_embedding_table(
            TEST_RAW_AUDIO_EMB_PATH
        )
    if face_audio_late_fusion_enabled():
        if not os.path.exists(TEST_FACE_EMB_PATH):
            raise FileNotFoundError(
                f"Face embedding file not found: {TEST_FACE_EMB_PATH}. "
                "Generate it with: python -m "
                "VACE_IEMOCAP.precompute_iemocap_pkl_face_embeddings "
                "--split all"
            )
        face_embeddings, face_dim, face_meta = load_audio_embedding_table(
            TEST_FACE_EMB_PATH
        )
        print(
            "Loaded direct face embeddings: "
            f"test={len(face_embeddings)} dim={face_dim} "
            f"encoder={face_meta.get('model_id', 'unknown')}"
        )
    HISTORY_WINDOW = int(os.environ.get("IEMOCAP_CONTEXT_TURNS", "3"))
    if HISTORY_WINDOW < 0:
        raise ValueError("IEMOCAP_CONTEXT_TURNS must be nonnegative")
    prompts, true_labels, metadata = [], [], []
    raw_audio_count = 0

    for i, row in df.iterrows():
        utt_id     = row['ID']
        session_id = str(utt_id)[:5]
        if session_id != TEST_SESSION:
            continue

        raw_emo = str(row['Emotion']).lower()
        if raw_emo not in current_map:
            continue

        target_emotion = current_map[raw_emo]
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

        prompts.append(instruction)
        true_labels.append(target_emotion)
        metadata.append({
            'ID':         utt_id,
            'Text':       current_text,
            'True_Label': target_emotion,
            'audio_desc': audio_desc,
            'face_desc': face_desc,
            'has_face_evidence': bool(
                utt_id in face_descs and face_desc.strip()
            ),
        })
        if raw_audio_dim is not None:
            raw_audio_emb = raw_audio_embeddings.get(utt_id)
            metadata[-1]["has_raw_audio"] = raw_audio_emb is not None
            raw_audio_count += int(raw_audio_emb is not None)
            if raw_audio_emb is None:
                raw_audio_emb = torch.zeros(raw_audio_dim)
            metadata[-1]["raw_audio_emb"] = raw_audio_emb.tolist()
        if face_dim is not None:
            face_emb = face_embeddings.get(utt_id)
            metadata[-1]["has_direct_face"] = face_emb is not None
            if face_emb is None:
                face_emb = torch.zeros(face_dim)
            metadata[-1]["face_emb"] = face_emb.tolist()

    if raw_audio_dim is not None:
        audio_coverage = raw_audio_count / max(len(prompts), 1)
        print(f"Test raw-audio coverage: {audio_coverage:.2%}")
        if (
            prompt_residual_enabled()
            and audio_coverage < PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE
        ):
            raise ValueError(
                f"Test raw-audio coverage {audio_coverage:.2%} is below "
                f"{PROMPT_RESIDUAL_MIN_AUDIO_COVERAGE:.2%}"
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
    return (
        (description_embeds * mask).sum(dim=1)
        / mask.sum(dim=1).clamp_min(1)
    )


def build_evidence_spans(tokenizer, input_ids):
    facial_marker = evidence_marker_ids(tokenizer,
        "[Facial Expression]:",
        add_special_tokens=False,
    )
    vocal_marker = evidence_marker_ids(tokenizer,
        "[Vocal Tone]:",
        add_special_tokens=False,
    )
    current_marker = evidence_marker_ids(tokenizer,
        "[Current Utterance]:\n",
        add_special_tokens=False,
    )
    current_dialogue_marker = evidence_marker_ids(tokenizer,
        "[Current Dialogue]:",
        add_special_tokens=False,
    )
    output_marker = evidence_marker_ids(tokenizer,
        "Output exactly one of the following emotions:",
        add_special_tokens=False,
    )
    visual_spans = find_optional_bounded_content_spans(
        input_ids,
        facial_marker,
        vocal_marker,
    )
    audio_spans = find_bounded_content_spans(
        input_ids,
        vocal_marker,
        output_marker,
    )
    text_spans = find_optional_bounded_content_spans(
        input_ids,
        current_marker,
        facial_marker,
    )
    fallback_text_spans = find_optional_bounded_content_spans(
        input_ids,
        current_dialogue_marker,
        output_marker,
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


def build_label_token_ids(tokenizer):
    label_options = {}
    for emo in VALID_EMOTIONS:
        variants = []
        for variant in [emo, " " + emo, emo.capitalize(), emo.title()]:
            token_ids = tokenizer.encode(variant, add_special_tokens=False)
            if token_ids:
                variants.append(token_ids)
        label_options[emo] = variants
    return label_options


def score_text_emotions_fast(model, tokenizer, prompts):
    tokenizer.padding_side = "left"
    device = get_primary_device(model)
    chat_prompts = []
    for prompt in prompts:
        chat_prompts.append(
            apply_generation_chat_template(tokenizer, [{"role": "user", "content": prompt}])
        )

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
    sequence_positions = torch.arange(
        tokenized["attention_mask"].shape[1],
        device=device,
    ).unsqueeze(0)
    last_indices = (
        sequence_positions * tokenized["attention_mask"].long()
    ).max(dim=1).values
    batch_idx = torch.arange(tokenized["input_ids"].shape[0], device=device)
    last_logits = outputs.logits[batch_idx, last_indices]
    log_probs = F.log_softmax(last_logits, dim=-1)

    label_token_ids = build_label_token_ids(tokenizer)
    scores = torch.empty((len(prompts), len(VALID_EMOTIONS)), dtype=log_probs.dtype, device=device)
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
    scores = torch.zeros((len(labels), len(VALID_EMOTIONS)), device=device)
    for idx, (label, conf) in enumerate(zip(labels, confidences)):
        scores[idx, VALID_EMOTIONS.index(label)] = 0.5 + 0.5 * float(conf)
    return scores


def residual_gate_from_confidence(confidences, alpha, threshold):
    low_conf = torch.clamp(threshold - confidences, min=0.0)
    normalized = low_conf / max(threshold, 1e-6)
    return float(alpha) * normalized


def load_model_and_tokenizer():
    adapter_text = "with LoRA adapter"
    print(f"Loading 4-bit base model {adapter_text}...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    validate_adapter(BASE_MODEL_ID, LORA_ADAPTER_DIR)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    configure_tokenizer(tokenizer, BASE_MODEL_ID)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    loaded_base_model = load_causal_lm(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map=resolve_device_map(),
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(loaded_base_model, LORA_ADAPTER_DIR)
    if (
        raw_audio_enabled()
        or residual_fusion_enabled()
        or prompt_residual_enabled()
    ):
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
                        use_cosine_feature=bool(
                            raw_payload.get(
                                "face_validation_use_cosine",
                                True,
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
                        use_cosine_feature=bool(
                            raw_payload.get(
                                "face_validation_use_cosine",
                                False,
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
    contrastive = VisualContrastiveConfig.from_env(dataset='iemocap')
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
    bypass_prompt_residual = use_prompt_residual and PROMPT_RESIDUAL_SCALE == 0.0
    device = get_primary_device(model)
    prompt_residual_norms = []
    face_validation_gates = []
    late_class_gates = []
    late_gold_class_gates = []
    eval_batch_size = int(
        os.environ.get(
            "IEMOCAP_RESIDUAL_EVAL_BATCH_SIZE" if use_residual_fusion else "IEMOCAP_EVAL_BATCH_SIZE",
            "2" if use_residual_fusion else "8",
        )
    )

    with torch.no_grad():
        for i in tqdm(range(0, len(prompts), eval_batch_size), desc="Testing"):
            batch_prompts = prompts[i:i + eval_batch_size]
            batch_metadata = metadata[i:i + eval_batch_size] if metadata is not None else None

            chat_prompts = [
                apply_generation_chat_template(tokenizer, [{"role": "user", "content": p}])
                for p in batch_prompts
            ]

            inputs = tokenizer(
                chat_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
                **chat_tokenizer_kwargs(tokenizer),
            )
            inputs = move_batch_to_device(inputs, device)
            token_kwargs = token_contrastive_kwargs(
                model, tokenizer, batch_prompts, batch_metadata, inputs['input_ids'].shape[1],
                config=contrastive, pool_descriptions=pool_audio_descriptions,
                build_spans=build_evidence_spans,
                render_prompt=lambda tok, p: apply_generation_chat_template(tok, [{'role': 'user', 'content': p}]),
                scale=PROMPT_RESIDUAL_SCALE, labels=VALID_EMOTIONS,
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
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=10,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    **token_kwargs,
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
                        item.get("audio_desc", "normal speech volume")
                        for item in batch_metadata
                    ]
                    description_emb = pool_audio_descriptions(
                        model,
                        tokenizer,
                        descriptions,
                    )
                    projector = model.audio_prompt_residual_projector
                    projector_device = next(projector.parameters()).device
                    if use_face_validation:
                        face_descriptions = [
                            item.get(
                                "face_gate_desc",
                                item.get("face_desc", "neutral expression"),
                            )
                            for item in batch_metadata
                        ]
                        face_emb = pool_audio_descriptions(
                            model,
                            tokenizer,
                            face_descriptions,
                        )
                        has_face_evidence = [
                            bool(item.get("has_face_evidence", False))
                            for item in batch_metadata
                        ]
                        routed_evidence = None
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
                        routed_evidence = None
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
                        vocal_spans = find_bounded_content_spans(
                            inputs["input_ids"],
                            tokenizer.encode(
                                "[Vocal Tone]:",
                                add_special_tokens=False,
                            ),
                            tokenizer.encode(
                                "Output exactly one of the following emotions:",
                                add_special_tokens=False,
                            ),
                        )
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
                outputs = model.generate(
                    input_ids=generation_input_ids,
                    inputs_embeds=prefixed_inputs["inputs_embeds"],
                    attention_mask=prefixed_inputs["attention_mask"],
                    max_new_tokens=10,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    **token_kwargs,
                )
                input_length = generation_input_ids.shape[1]
            else:
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=10,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    **token_kwargs,
                )
                input_length = inputs["input_ids"].shape[1]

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
                            item["face_emb"],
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
                late_scale = FACE_AUDIO_LATE_FUSION_SCALE
                late_outputs = late_head(
                    raw_audio_emb.to(late_device),
                    face_emb.to(late_device),
                    baseline_scores.to(late_device),
                    has_audio=has_audio,
                    has_face=has_face,
                    fusion_scale=late_scale,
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
                    item["Face_Audio_Late_Scale"] = late_scale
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
                        late_outputs["audio_logits"][row_index].argmax().item()
                    )
                    face_index = int(
                        late_outputs["face_logits"][row_index].argmax().item()
                    )
                    item["Audio_Head_Pred"] = VALID_EMOTIONS[audio_index]
                    item["Face_Head_Pred"] = VALID_EMOTIONS[face_index]
                if late_scale != 0.0:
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
                    text_scores = score_text_emotions_fast(model, tokenizer, batch_prompts)
                else:
                    text_scores = score_text_emotions_fast(model, tokenizer, batch_prompts)
                text_probs = torch.softmax(text_scores, dim=-1)
                text_conf = text_probs.max(dim=-1).values.to(device)
                raw_audio_emb = torch.stack(
                    [
                        torch.tensor(item["raw_audio_emb"], dtype=torch.float32)
                        for item in batch_metadata
                    ]
                ).to(device)
                audio_scores = score_audio_residual(model, raw_audio_emb)
                residual_scale = float(getattr(model, "audio_residual_alpha", RESIDUAL_FUSION_ALPHA))
                residual_gate = residual_gate_from_confidence(
                    text_conf,
                    residual_scale,
                    RESIDUAL_TEXT_CONF_THRESHOLD,
                )
                baseline_scores = baseline_scores_from_labels(baseline_preds, text_conf, device)
                fused_scores = baseline_scores + residual_gate.unsqueeze(-1) * audio_scores
                pred_indices = fused_scores.argmax(dim=-1).tolist()
                baseline_preds = [VALID_EMOTIONS[idx] for idx in pred_indices]

            all_preds.extend(baseline_preds)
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

def main():
    print("Building test prompts...")
    prompts, true_labels, metadata = build_test_prompts(TEST_CSV, TEST_FACE_JSON, TEST_AUDIO_JSON)
    if SHUFFLE_FACE_VALIDATION:
        shuffled_face_descriptions = [
            item.get("face_desc", "neutral expression")
            for item in metadata
        ]
        random.Random(SHUFFLE_FACE_VALIDATION_SEED).shuffle(
            shuffled_face_descriptions
        )
        for item, shuffled_description in zip(
            metadata,
            shuffled_face_descriptions,
        ):
            item["face_gate_desc"] = shuffled_description
        if face_audio_late_fusion_enabled():
            shuffled_face_evidence = [
                (
                    item.get("face_emb"),
                    bool(item.get("has_direct_face", False)),
                )
                for item in metadata
            ]
            random.Random(SHUFFLE_FACE_VALIDATION_SEED).shuffle(
                shuffled_face_evidence
            )
            for item, (shuffled_embedding, shuffled_has_face) in zip(
                metadata,
                shuffled_face_evidence,
            ):
                item["face_emb"] = shuffled_embedding
                item["has_direct_face"] = shuffled_has_face
        print(
            "Face-validation evidence shuffled for gate ablation: "
            f"seed={SHUFFLE_FACE_VALIDATION_SEED}"
        )
    print("================ First Test Prompt ================")
    print(prompts[0])

    print("===================================================")
    if not prompts:
        print("No test data was loaded. Please check the configured paths.")
        return

    print(f"Loaded {len(prompts)} test samples.")
    print(f"Raw audio enabled: {raw_audio_enabled()}")
    print(f"Prompt residual enabled: {prompt_residual_enabled()}")
    if prompt_residual_enabled():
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
        print(f"Residual fusion enabled: {residual_fusion_enabled()}")
        print(f"Residual alpha: {RESIDUAL_FUSION_ALPHA}")
        print(f"Residual text confidence threshold: {RESIDUAL_TEXT_CONF_THRESHOLD}")
    if residual_fusion_enabled() and not raw_audio_enabled():
        raise ValueError("IEMOCAP_RAW_AUDIO_RESIDUAL_FUSION=1 requires IEMOCAP_ENABLE_RAW_AUDIO=1")
    if prompt_residual_enabled() and not raw_audio_enabled():
        raise ValueError(
            "IEMOCAP_RAW_AUDIO_PROMPT_RESIDUAL=1 requires "
            "IEMOCAP_ENABLE_RAW_AUDIO=1"
        )
    if (
        face_validated_prompt_residual_enabled()
        and not prompt_residual_enabled()
    ):
        raise ValueError(
            "IEMOCAP_FACE_VALIDATED_PROMPT_RESIDUAL=1 requires "
            "IEMOCAP_RAW_AUDIO_PROMPT_RESIDUAL=1"
        )
    if face_audio_late_fusion_enabled() and not raw_audio_enabled():
        raise ValueError(
            "IEMOCAP_FACE_AUDIO_LATE_FUSION=1 requires "
            "IEMOCAP_ENABLE_RAW_AUDIO=1"
        )
    if face_audio_late_fusion_enabled() and (
        prompt_residual_enabled() or residual_fusion_enabled()
    ):
        raise ValueError(
            "Face-audio late fusion is a separate experiment from prompt "
            "residual and residual fusion"
        )

    from common.eval_sharding import select_shard
    shard_config = VisualContrastiveConfig.from_env(dataset='iemocap')
    shard_batch = shard_config.batch_size if shard_config.enabled and shard_config.mode == 'labels' else int(os.environ.get('IEMOCAP_EVAL_BATCH_SIZE', '8'))
    prompts, true_labels, metadata = select_shard(prompts, true_labels, metadata, shard_batch)
    global OUTPUT_CSV
    OUTPUT_CSV = os.environ.get('IEMOCAP_EVAL_OUTPUT_CSV', OUTPUT_CSV)
    tokenizer, model = load_model_and_tokenizer()
    all_preds = generate_predictions(tokenizer, model, prompts, metadata)
    report_contrastive_comparison(metadata, true_labels, all_preds, VALID_EMOTIONS)

    print("\n" + "=" * 50)
    print("IEMOCAP Multimodal Test Set Results")
    print("=" * 50)

    overall_acc = accuracy_score(true_labels, all_preds)
    weighted_f1 = f1_score(true_labels, all_preds, average='weighted', labels=VALID_EMOTIONS)

    print(f"Overall Accuracy:  {overall_acc:.5%}")
    print(f"Weighted F1-Score: {weighted_f1:.5f}\n")

    print("Detailed Classification Report:")
    print(classification_report(
        true_labels, all_preds,
        target_names=VALID_EMOTIONS,
        labels=VALID_EMOTIONS,
        zero_division=0,
        digits=5,
    ))

    for i, meta in enumerate(metadata):
        meta['Pred_Label'] = all_preds[i]

    clean_metadata = []
    for item in metadata:
        clean_item = dict(item)
        clean_item.pop("raw_audio_emb", None)
        clean_item.pop("face_emb", None)
        clean_metadata.append(clean_item)
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    pd.DataFrame(clean_metadata).to_csv(OUTPUT_CSV, index=False)
    print(f"Predictions saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
