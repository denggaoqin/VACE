
from __future__ import annotations

import math
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from common.modality_control import contrast_modality, available as modality_available
from common.raw_audio import VisionAnchoredEvidenceRouter
from common.visual_contrastive import prepare_branch, score_full_labels, adaptive_sample_alphas


class MissingVisualContrastiveProcessor(LogitsProcessor):
    def __init__(self, model, embeddings, attention_mask, normal_prompt_width,
                 available, config, rows):
        self.model = model
        self.embeddings = embeddings
        self.mask = attention_mask
        self.prompt_width = normal_prompt_width
        self.available = torch.tensor(available, device=embeddings.device, dtype=torch.bool)
        self.config = config
        self.rows = rows
        self.alphas = torch.tensor([row.get('VCD_Alpha', config.alpha) for row in rows],
                                   device=embeddings.device, dtype=torch.float32)
        self.cache = None
        self.seen_tokens = 0
        eos = model.generation_config.eos_token_id
        self.eos = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))

    @torch.inference_mode()
    def __call__(self, input_ids, scores):
        if input_ids.shape[0] != len(self.rows):
            raise ValueError('Token VCD supports greedy decoding without beam expansion')
        generated = input_ids[:, self.prompt_width:]
        if self.cache is None:
            if generated.shape[1] != 0:
                raise ValueError('The first token VCD call must precede any generated tokens')
            position_ids = (self.mask.long().cumsum(-1) - 1).clamp_min(0)
            outputs = self.model(inputs_embeds=self.embeddings, attention_mask=self.mask,
                                 position_ids=position_ids, use_cache=True, return_dict=True,
                                 logits_to_keep=1)
            self.embeddings = None
        else:
            if generated.shape[1] != self.seen_tokens + 1:
                raise ValueError('Token VCD requires one new shared token per decoding step')
            token = generated[:, -1:].to(self.mask.device)
            self.mask = torch.cat([self.mask, torch.ones_like(token, dtype=self.mask.dtype)], dim=1)
            position_ids = (self.mask.long().cumsum(-1) - 1).clamp_min(0)[:, -1:]
            outputs = self.model(input_ids=token, attention_mask=self.mask,
                                 position_ids=position_ids, past_key_values=self.cache,
                                 use_cache=True, return_dict=True, logits_to_keep=1)
        self.cache = outputs.past_key_values
        if self.cache is None:
            raise RuntimeError('Token VCD requires KV caching in the degraded branch')
        self.seen_tokens = generated.shape[1]
        bad = outputs.logits[:, -1].float().to(scores.device)
        if not torch.isfinite(bad).all():
            raise ValueError('Non-finite degraded-branch logits in token VCD')
        finished = torch.zeros_like(self.available)
        for eos in self.eos:
            finished |= (generated.to(self.mask.device) == eos).any(dim=-1)
        active = (self.available & ~finished & (self.alphas > 0)).to(scores.device)
        # scores already include the normal generate() processors. Preserve any
        # forbidden tokens, and never apply contrast/filtering to missing faces.
        normal = scores.float()
        plausible = normal >= normal.max(-1, keepdim=True).values + math.log(self.config.beta)
        contrast = normal + self.alphas.to(scores.device)[:, None] * (normal - bad)
        contrast = contrast.masked_fill(~plausible, -torch.inf)
        result = torch.where(active[:, None], contrast, normal).to(scores.dtype)
        changed = result.argmax(-1) != scores.argmax(-1)
        for i, row in enumerate(self.rows):
            if bool(active[i]):
                row['VCD_Generated_Steps'] += 1
                row['VCD_Local_Token_Changes'] += int(changed[i])
        return result


def token_contrastive_kwargs(model, tokenizer, prompts, rows, normal_prompt_width, *,
                             config, pool_descriptions, build_spans, render_prompt, scale,
                             labels=None):
    """Return {} at alpha=0: the original generate invocation stays unchanged."""
    if not config.enabled or config.mode != 'token':
        return {}
    if rows is None or len(rows) != len(prompts):
        raise ValueError('Token VCD requires aligned evidence metadata')
    if config.max_prompt_tokens != 1024:
        raise ValueError('Token VCD must use the original evaluator prompt limit of 1024')
    if not isinstance(getattr(model, 'audio_prompt_residual_projector', None), VisionAnchoredEvidenceRouter):
        raise ValueError('Token VCD requires a loaded VAER router checkpoint')
    if model.training:
        raise ValueError('Token VCD requires model.eval()')
    if any(any(k.startswith('face_gate_') for k in row) for row in rows):
        raise ValueError('Disable shuffled-face validation for token VCD')
    selected = contrast_modality(model.audio_prompt_residual_projector)
    available = modality_available(rows, selected, prompts)
    for row, present in zip(rows, available):
        row.update(Contrast_Modality=selected, Contrast_Available=present)
    for row, present in zip(rows, available):
        row.update(VCD_Mode='token', VCD_Alpha=config.alpha if present else 0.,
                   VCD_Degradation='missing_'+selected, VCD_Contrast_Modality=selected, VCD_Modality_Available=present, VCD_Beta=config.beta,
                   VCD_Generated_Steps=0, VCD_Local_Token_Changes=0)
    if config.alpha == 0 or not any(available):
        if config.adaptive_alpha:
            zeros = torch.zeros(len(rows), 1)
            adaptive_sample_alphas(zeros, zeros, rows, config, scoring_computed=False)
        return {}
    evidence = [{key: row[key] for key in ('audio_desc', 'face_desc', 'raw_audio_emb',
                'face_emb', 'has_raw_audio', 'has_face_evidence') if key in row} for row in rows]
    if config.adaptive_alpha:
        if not labels:
            raise ValueError('Adaptive token VCD requires the candidate emotion labels')
        # Score in small batches: do not allocate two full branch logits at the
        # legacy generation batch size. Recompute the bad prefill for generation.
        branch_kwargs = dict(config=config, pool_descriptions=pool_descriptions,
                             build_spans=build_spans, render_prompt=render_prompt, scale=scale)
        for start in range(0, len(prompts), config.batch_size):
            stop = start + config.batch_size
            branch_scores = []
            for degraded in (False, True):
                embeds, mask = prepare_branch(model, tokenizer, prompts[start:stop],
                    evidence[start:stop], degraded=degraded, **branch_kwargs)
                branch_scores.append(score_full_labels(model, tokenizer, embeds, mask, labels, config))
                del embeds, mask
            adaptive_sample_alphas(*branch_scores, rows[start:stop], config)
        if not any(row['VCD_Alpha'] > 0 for row in rows):
            return {}
    embeds, mask = prepare_branch(model, tokenizer, prompts, evidence, degraded=True,
        config=config, pool_descriptions=pool_descriptions, build_spans=build_spans,
        render_prompt=render_prompt, scale=scale, diagnostic_rows=rows)
    processor = MissingVisualContrastiveProcessor(model, embeds, mask, normal_prompt_width,
                                                 available, config, rows)
    return {'logits_processor': LogitsProcessorList([processor])}
