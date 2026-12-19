
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
import re

import torch
from torch.nn import functional as F
from tqdm import tqdm

from common.Visual_cue import MISSING_FACE_DESCRIPTION
from common.raw_audio import VisionAnchoredEvidenceRouter, add_evidence_to_spans, parse_bool_env
from common.modality_control import contrast_modality, available as modality_available, degrade, router_inputs, injection_kwargs, mute_degraded_routes
from common.backbones import chat_tokenizer_kwargs, label_end_ids
from common.backbone_embeddings import tag_embeddings
from common.vaer_diagnostics import diagnostics_enabled


@dataclass(frozen=True)
class VisualContrastiveConfig:
    enabled: bool = False
    alpha: float = .3
    beta: float = .1
    length_norm: str = 'mean'
    include_eos: bool = True
    batch_size: int = 2
    max_prompt_tokens: int = 1024
    mode: str = 'labels'
    adaptive_alpha: bool = False
    js_low: float = 0.0
    js_high: float = 0.01

    @classmethod
    def from_env(cls, dataset=None):
        if not parse_bool_env(os.environ.get('VAER_VCD'), default=False):
            return cls()
        cfg = cls(True, float(os.environ.get('VAER_VCD_ALPHA', '.3')),
                  float(os.environ.get('VAER_VCD_BETA', '.1')),
                  os.environ.get('VAER_VCD_LENGTH_NORM', 'mean'),
                  parse_bool_env(os.environ.get('VAER_VCD_INCLUDE_EOS'), default=True),
                  int(os.environ.get('VAER_VCD_BATCH_SIZE', '2')),
                  int(os.environ.get('VAER_VCD_MAX_PROMPT_TOKENS', '1024')),
                  os.environ.get('VAER_VCD_MODE', 'labels'),
                  parse_bool_env(os.environ.get('VAER_VCD_ADAPTIVE_ALPHA'), default=False),
                  float(os.environ.get('VAER_VCD_JS_LOW', '0.0')),
                  float(os.environ.get('VAER_VCD_JS_HIGH', '0.01')))
        if (not math.isfinite(cfg.alpha) or cfg.alpha < 0 or
                not math.isfinite(cfg.beta) or not 0 < cfg.beta <= 1 or
                cfg.length_norm not in {'mean', 'sum'} or cfg.batch_size < 1 or
                cfg.max_prompt_tokens < 1 or cfg.mode not in {'labels', 'token'} or
                not math.isfinite(cfg.js_low) or not math.isfinite(cfg.js_high) or
                not 0 <= cfg.js_low < cfg.js_high <= 1):
            raise ValueError(f'Invalid VAER VCD configuration: {cfg}')
        return cfg


def remove_visual_description(prompt):
    """Replace only the bounded facial section, preserving text and audio."""
    pattern = r'(\[Facial Expression\]:)[\s\S]*?(?=\[Vocal Tone\]:)'
    result, count = re.subn(pattern, lambda m: m.group(1) + ' ' + MISSING_FACE_DESCRIPTION + '\n', prompt)
    if count != 1:
        raise ValueError('VCD requires exactly one facial section followed by a vocal section')
    return result


def adaptive_sample_alphas(normal, degraded, rows, config, *, scoring_computed=True):
    """Inference-only JS gate. First version uses binary visual availability.

    Availability is a fallback, not a calibrated face-quality probability. No
    gold labels, correctness, router gates or test-set quantiles enter this rule.
    Candidate distributions are softmaxes of the configured full-label scores.
    """
    if normal.shape != degraded.shape or normal.ndim != 2 or len(rows) != normal.shape[0]:
        raise ValueError('Adaptive alpha requires aligned candidate scores and evidence rows')
    if not torch.isfinite(normal).all() or not torch.isfinite(degraded).all():
        raise ValueError('Non-finite scores for adaptive alpha')
    log_p = normal.float().log_softmax(-1)
    log_q = degraded.float().log_softmax(-1)
    log_m = torch.logaddexp(log_p, log_q) - math.log(2.)
    js = (0.5 * ((log_p.exp() * (log_p - log_m)).sum(-1) +
                 (log_q.exp() * (log_q - log_m)).sum(-1)) / math.log(2.)).clamp(0, 1)
    reliability = torch.tensor([bool(r.get('Contrast_Available', r.get('has_face_evidence', False))) for r in rows],
                               device=js.device, dtype=js.dtype)
    gate = ((js - config.js_low) / (config.js_high - config.js_low)).clamp(0, 1)
    alpha = config.alpha * reliability * gate
    for i, row in enumerate(rows):
        row.update(VCD_Adaptive_Alpha=True, VCD_Alpha=float(alpha[i]),
                   VCD_Alpha_Max=config.alpha, VCD_JS=float(js[i]),
                   VCD_JS_Computed=scoring_computed,
                   VCD_JS_Low=config.js_low, VCD_JS_High=config.js_high,
                   VCD_Visual_Reliability=float(reliability[i]),
                   VCD_Reliability_Source='binary_modality_availability' if any('Contrast_Modality' in r and r['Contrast_Modality'] != 'visual' for r in rows) else 'binary_visual_availability')
    return alpha


def combine_scores(normal, degraded, available, config, sample_alphas=None):
    """Plausibility uses normal-branch candidate probabilities, not gold labels."""
    if normal.shape != degraded.shape or normal.ndim != 2:
        raise ValueError('Expected matching [batch, classes] score matrices')
    if not torch.isfinite(normal).all() or not torch.isfinite(degraded).all():
        raise ValueError('Non-finite label likelihood in VCD')
    alpha = torch.as_tensor(available, device=normal.device, dtype=normal.dtype) * config.alpha
    if sample_alphas is not None:
        values = torch.as_tensor(sample_alphas, device=normal.device, dtype=normal.dtype)
        if values.shape != alpha.shape or not torch.isfinite(values).all() or (values < 0).any() or (values > config.alpha).any():
            raise ValueError('Sample alphas must be finite, aligned and within [0, alpha_max]')
        alpha = torch.where(alpha > 0, values, torch.zeros_like(values))
    if alpha.shape != (normal.shape[0],):
        raise ValueError('Visual availability must match the score batch')
    # Apply no contrast or filtering to rows without visual evidence (or alpha=0).
    combined = normal + alpha[:, None] * (normal - degraded)
    plausible = normal >= normal.max(dim=-1, keepdim=True).values + math.log(config.beta)
    plausible = plausible | (alpha[:, None] == 0)
    return combined.masked_fill(~plausible, -torch.inf), plausible, alpha


def report_contrastive_comparison(metadata, true_labels, predictions, labels):
    """Post-inference evaluation only; never called to choose a prediction."""
    if metadata and metadata[0].get('VCD_Adaptive_Alpha', False):
        values = [r['VCD_Alpha'] for r in metadata]
        divergences = [r['VCD_JS'] for r in metadata]
        print('VCD adaptive alpha summary:', json.dumps(dict(
            mean=sum(values) / len(values), min=min(values), max=max(values),
            active_samples=sum(v > 0 for v in values), total_samples=len(values),
            mean_js=sum(divergences) / len(divergences),
            reliability_source='binary_visual_availability')))
    if not metadata or 'VCD_Baseline_Pred' not in metadata[0]:
        return None
    if len(metadata) != len(true_labels) or len(metadata) != len(predictions):
        raise ValueError('Mismatched lengths in VCD paired evaluation')
    from sklearn.metrics import accuracy_score, f1_score
    baseline = [row['VCD_Baseline_Pred'] for row in metadata]
    summary = {
        'normal_full_label_accuracy': float(accuracy_score(true_labels, baseline)),
        'normal_full_label_weighted_f1': float(f1_score(true_labels, baseline, labels=labels, average='weighted', zero_division=0)),
        'contrastive_accuracy': float(accuracy_score(true_labels, predictions)),
        'contrastive_weighted_f1': float(f1_score(true_labels, predictions, labels=labels, average='weighted', zero_division=0)),
        'changed_predictions': sum(a != b for a, b in zip(baseline, predictions)),
        'corrected_samples': sum(a != y and b == y for a, b, y in zip(baseline, predictions, true_labels)),
        'broken_samples': sum(a == y and b != y for a, b, y in zip(baseline, predictions, true_labels)),
    }
    print('VCD paired evaluation (full-label baseline):', json.dumps(summary))
    return summary


@torch.inference_mode()
def score_full_labels(model, tokenizer, inputs_embeds, attention_mask, labels, config):
    """Teacher-force each full candidate label, including EOS when configured.

    Prompts must be left-padded with a valid last token; padding remains masked.
    Only candidate-token logits are converted to fp32 to limit memory use.
    """
    if not labels or len(set(labels)) != len(labels):
        raise ValueError('Candidate labels must be non-empty and unique')
    if not attention_mask[:, -1].bool().all():
        raise ValueError('Full-label scoring requires left-padded prompts')
    width = inputs_embeds.shape[1]
    scores = []
    for label in labels:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if not ids:
            raise ValueError(f'Empty label tokenization: {label}')
        if config.include_eos:
            if tokenizer.eos_token_id is None:
                raise ValueError('EOS scoring requested but tokenizer has no EOS token')
            ids = ids + label_end_ids(tokenizer)
        targets = torch.tensor(ids, device=inputs_embeds.device).expand(inputs_embeds.shape[0], -1)
        tail = model.get_input_embeddings()(targets).to(inputs_embeds)
        embeds = torch.cat([inputs_embeds, tail], dim=1)
        original_ids = getattr(inputs_embeds, "_vaer_token_ids", None)
        if original_ids is not None:
            tag_embeddings(embeds, torch.cat([original_ids, targets], dim=1))
        mask = torch.cat([attention_mask, torch.ones_like(targets, dtype=attention_mask.dtype)], dim=1)
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        outputs = model(inputs_embeds=embeds, attention_mask=mask, position_ids=positions,
                        use_cache=False, return_dict=True)
        logits = outputs.logits[:, width - 1:width + len(ids) - 1].float()
        token_scores = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        score = token_scores.mean(-1) if config.length_norm == 'mean' else token_scores.sum(-1)
        scores.append(score)
        del outputs, logits, token_scores, embeds, tail
    return torch.stack(scores, dim=-1)


@torch.inference_mode()
def prepare_branch(model, tokenizer, prompts, metadata, *, degraded, pool_descriptions,
                   build_spans, render_prompt, scale, config, diagnostic_rows=None,
                   diagnostic_prefix=None):
    router = model.audio_prompt_residual_projector
    selected = contrast_modality(router)
    degraded_visual = degraded and selected == 'visual'
    if degraded and selected != 'visual':
        prompts, metadata = degrade(prompts, metadata, selected)
    if degraded_visual:
        prompts = [remove_visual_description(p) for p in prompts]
    texts = [render_prompt(tokenizer, p) for p in prompts]
    # Work with a local tokenizer setting and restore it even on failure.
    previous_padding = tokenizer.padding_side
    tokenizer.padding_side = 'left'
    try:
        tokens = tokenizer(texts, return_tensors='pt', padding=True, truncation=True,
                           max_length=config.max_prompt_tokens, **chat_tokenizer_kwargs(tokenizer))
    finally:
        tokenizer.padding_side = previous_padding
    device = model.get_input_embeddings().weight.device
    tokens = {k: v.to(device) for k, v in tokens.items()}
    spans = build_spans(tokenizer, tokens['input_ids'])
    # Avoid silently comparing branches whose visual evidence was truncated.
    if any(span is None for span in spans['visual']):
        raise ValueError('VCD facial span missing after tokenization/truncation; inspect prompt length/markers')
    original = model.get_input_embeddings()(tokens['input_ids'])
    audio = torch.tensor([r['raw_audio_emb'] for r in metadata], device=device, dtype=torch.float32)
    audio_desc = pool_descriptions(model, tokenizer, [r['audio_desc'] for r in metadata])
    has_audio = [bool(r.get('has_raw_audio', False)) for r in metadata]
    has_face = [False if degraded_visual else bool(r.get('has_face_evidence', False)) for r in metadata]
    if all('face_emb' in r for r in metadata):
        face = torch.tensor([r['face_emb'] for r in metadata], device=device, dtype=torch.float32)
        if degraded_visual:
            face = torch.zeros_like(face)
    elif any('face_emb' in r for r in metadata):
        raise ValueError('Mixed direct-face metadata formats in one batch')
    else:
        descriptions = [MISSING_FACE_DESCRIPTION if degraded_visual else r['face_desc'] for r in metadata]
        face = pool_descriptions(model, tokenizer, descriptions)
        if degraded_visual:
            face = torch.zeros_like(face)
    extra = router_inputs(router, model, tokens['input_ids'], spans, has_audio)
    if getattr(router, 'anchor_modality', 'visual') == 'text':
        extra['has_text'] = [not (degraded and selected == 'text')] * len(prompts)
    routed = router(audio, audio_desc, face, has_face=has_face, **extra)
    if degraded and selected != 'visual':
        routed = mute_degraded_routes(routed, selected)
    fused = add_evidence_to_spans(original,
        {name: routed[name + '_delta'] * scale for name in ('visual', 'text', 'audio')},
        spans, has_audio=has_audio, has_face=has_face, **injection_kwargs(router),
        diagnostic_rows=diagnostic_rows if diagnostics_enabled() else None,
        diagnostic_prefix=diagnostic_prefix or ('Diag_Missing' if degraded else 'Diag_Normal'),
        diagnostic_gates=routed['route_gates'], diagnostic_attention_mask=tokens['attention_mask'])
    return tag_embeddings(fused, tokens['input_ids']), tokens['attention_mask']


@torch.inference_mode()
def visual_contrastive_predictions(tokenizer, model, prompts, metadata, labels, *,
                                  config, pool_descriptions, build_spans, render_prompt, scale):
    if not isinstance(getattr(model, 'audio_prompt_residual_projector', None), VisionAnchoredEvidenceRouter):
        raise ValueError('VAER VCD requires a loaded VAER router checkpoint and raw audio enabled')
    if model.training:
        raise ValueError('Visual contrastive inference requires model.eval()')
    if metadata is None or len(prompts) != len(metadata):
        raise ValueError('VCD requires one evidence metadata record per prompt')
    if any(any(k.startswith('face_gate_') for k in r) for r in metadata):
        raise ValueError('Disable shuffled-face validation when using VCD')
    print('VAER modality contrastive classification:', asdict(config))
    selected = contrast_modality(model.audio_prompt_residual_projector)
    print(f'Degradation=missing {selected}; baseline=full-label likelihood, not free generation')
    print('The degraded branch removes target-modality evidence; this is not a causal-effect estimate.')
    predictions = []
    kwargs = dict(pool_descriptions=pool_descriptions, build_spans=build_spans,
                  render_prompt=render_prompt, scale=scale, config=config)
    for start in tqdm(range(0, len(prompts), config.batch_size), desc='VCD scoring'):
        batch_prompts = prompts[start:start + config.batch_size]
        rows = metadata[start:start + config.batch_size]
        # Explicit allowlist: gold labels, IDs, and utterance annotations never enter scoring.
        evidence = [{k: r[k] for k in ('audio_desc', 'face_desc', 'raw_audio_emb',
                     'face_emb', 'has_raw_audio', 'has_face_evidence') if k in r} for r in rows]
        normal_inputs, normal_mask = prepare_branch(model, tokenizer, batch_prompts, evidence, degraded=False, diagnostic_rows=rows, **kwargs)
        normal = score_full_labels(model, tokenizer, normal_inputs, normal_mask, labels, config)
        del normal_inputs, normal_mask
        available = modality_available(evidence, selected, batch_prompts)
        for row, present in zip(rows, available):
            row.update(Contrast_Modality=selected, Contrast_Available=present)
        degraded_computed = config.alpha > 0 and any(available)
        if degraded_computed:
            bad_inputs, bad_mask = prepare_branch(model, tokenizer, batch_prompts, evidence, degraded=True, diagnostic_rows=rows, **kwargs)
            degraded = score_full_labels(model, tokenizer, bad_inputs, bad_mask, labels, config)
            del bad_inputs, bad_mask
        else:
            degraded = normal.clone()
        sample_alphas = adaptive_sample_alphas(normal, degraded, rows, config,
            scoring_computed=degraded_computed) if config.adaptive_alpha else None
        final, plausible, alpha = combine_scores(normal, degraded, available, config, sample_alphas)
        baseline = normal.argmax(-1).tolist()
        predicted = final.argmax(-1).tolist()
        for index, row in enumerate(rows):
            predictions.append(labels[predicted[index]])
            def dump_scores(values):
                return json.dumps({label: float(values[j]) for j, label in enumerate(labels)}, ensure_ascii=False)
            row.update(VCD_Alpha=float(alpha[index]), VCD_Config=json.dumps(asdict(config)),
                       VCD_Degradation='missing_'+selected, VCD_Visual_Available=bool(rows[index].get('has_face_evidence', False)), VCD_Modality_Available=available[index], VCD_Contrast_Modality=selected,
                       VCD_Degraded_Computed=degraded_computed,
                       VCD_Score_Changed=predicted[index] != baseline[index],
                       VCD_Baseline_Pred=labels[baseline[index]],
                       VCD_Normal_Scores=dump_scores(normal[index]),
                       VCD_Degraded_Scores=dump_scores(degraded[index]),
                       VCD_Final_Scores=json.dumps({label: float(final[index,j]) if plausible[index,j] else None
                                                  for j, label in enumerate(labels)}),
                       VCD_Plausible_Labels=json.dumps([label for j,label in enumerate(labels) if plausible[index,j]]))
    return predictions
