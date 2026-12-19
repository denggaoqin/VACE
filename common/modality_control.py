
import os
import re
import torch

MODALITIES = ('visual', 'audio', 'text')


def current_utterance_marker(anchor):
    # Qwen merges ":\n" into a different token from a standalone colon.
    # Retain legacy span matching for existing visual/audio checkpoints.
    return '[Current Utterance]:\n' if anchor == 'text' else '[Current Utterance]:'


def modality(value, name):
    if value not in MODALITIES:
        raise ValueError(f'{name} must be one of {MODALITIES}; got {value!r}')
    return value


def training_modalities():
    anchor = modality(os.environ.get('VAER_ANCHOR_MODALITY', 'visual'), 'VAER_ANCHOR_MODALITY')
    contrast = modality(os.environ.get('VAER_CONTRAST_MODALITY', anchor), 'VAER_CONTRAST_MODALITY')
    return anchor, contrast


def checkpoint_modalities(payload):
    anchor = modality(payload.get('anchor_modality', 'visual'), 'checkpoint anchor')
    contrast = modality(payload.get('contrast_modality', 'visual'), 'checkpoint contrast')
    requested = os.environ.get('VAER_ANCHOR_MODALITY')
    if requested is not None and modality(requested, 'VAER_ANCHOR_MODALITY') != anchor:
        raise ValueError(f'Checkpoint trained with {anchor} anchor, requested {requested}. Train a matching checkpoint; inference anchor substitution is a separate diagnostic.')
    return dict(anchor_modality=anchor, contrast_modality=contrast)


def contrast_modality(router):
    return modality(os.environ.get('VAER_CONTRAST_MODALITY', getattr(router, 'contrast_modality', 'visual')), 'VAER_CONTRAST_MODALITY')


def pool_utterance(model, input_ids, spans):
    """Only the bounded current-utterance field; never answer/label tokens."""
    embeds = model.get_input_embeddings()(input_ids)
    values = []
    for i, span in enumerate(spans['text']):
        if span is None or span[1] <= span[0]:
            raise ValueError('Text anchor requires an untruncated current-utterance span')
        values.append(embeds[i, span[0]:span[1]].mean(0))
    return torch.stack(values)


def router_inputs(router, model, input_ids, spans, has_audio):
    if router.anchor_modality == 'visual':
        return {}  # Exact legacy call and missing-face semantics.
    return dict(has_audio=has_audio, text_emb=pool_utterance(model, input_ids, spans) if router.anchor_modality == 'text' else None)


def injection_kwargs(router):
    return {} if getattr(router, 'anchor_modality', 'visual') == 'visual' else dict(audio_requires_face=False, text_requires_audio=True)


def available(rows, selected, prompts=None):
    if selected == 'visual':
        return [bool(r.get('has_face_evidence', False)) for r in rows]
    if selected == 'audio':
        return [bool(r.get('has_raw_audio', False)) for r in rows]
    if prompts is None:
        return [bool(r.get('Contrast_Available', True)) for r in rows]
    return [bool(current_text(p).strip()) for p in prompts]


def current_text(prompt):
    marker = '[Current Utterance]:' if '[Current Utterance]:' in prompt else '[Current Dialogue]:'
    stop = '[Facial Expression]:' if marker == '[Current Utterance]:' else 'Output exactly one of the following emotions:'
    match = re.search(re.escape(marker)+r'([\s\S]*?)(?='+re.escape(stop)+')', prompt)
    if not match:
        raise ValueError('Cannot locate bounded current utterance')
    return match.group(1)


def degrade(prompts, rows, selected):
    """Remove target modality from prompt and metadata, including historical cues."""
    from common.visual_contrastive import remove_visual_description
    from common.Visual_cue import MISSING_FACE_DESCRIPTION
    output_prompts, output_rows = [], []
    for prompt, row in zip(prompts, rows):
        row = dict(row)
        if selected == 'visual':
            prompt = remove_visual_description(prompt)
            row['face_desc'] = MISSING_FACE_DESCRIPTION
            row['has_face_evidence'] = False
            if 'face_emb' in row:
                row['face_emb'] = [0.] * len(row['face_emb'])
        else:
            from common.modality_masking import intervene
            dataset = 'iemocap' if '[Current Utterance]:' in prompt else 'meld'
            prompt, row = intervene(dataset, 'no_'+selected, prompt, row)
        output_prompts.append(prompt); output_rows.append(row)
    return output_prompts, output_rows


def mute_degraded_routes(routed, selected):
    """Remove information carried by target-derived residuals as well as prompts."""
    routed = dict(routed)
    # The route named "text" carries prosody-derived evidence, not transcript.
    routes = ('text', 'audio') if selected == 'audio' else () if selected == 'text' else ('visual',)
    routed['route_gates'] = routed['route_gates'].clone()
    for name in routes:
        routed[name+'_delta'] = routed[name+'_delta'] * 0
        routed[name+'_gate'] = routed[name+'_gate'] * 0
        routed['route_gates'][:, {'visual': 0, 'text': 1, 'audio': 2}[name]] = 0
    return routed
