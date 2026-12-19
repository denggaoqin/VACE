
import argparse
import json
import os
from pathlib import Path

MODELS = {
    'qwen': 'Qwen/Qwen2.5-7B-Instruct',
    'llama': 'meta-llama/Llama-3.1-8B-Instruct',
    'deepseek': 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
    'mistral': 'mistralai/Mistral-7B-Instruct-v0.3',
    'gemma': 'google/gemma-4-E4B-it',
    'gemma-base': 'google/gemma-4-E4B',
}
DEFAULT_CONFIG = Path(__file__).resolve().parents[1]/'configs/backbone.json'


def project_default_backbone():
    if DEFAULT_CONFIG.is_file():
        return json.loads(DEFAULT_CONFIG.read_text()).get('default_backbone','qwen')
    return 'qwen'


def resolve_backbone(value=None):
    value = value or os.environ.get('VAER_BACKBONE') or project_default_backbone()
    if value in MODELS:
        return MODELS[value]
    if value in MODELS.values() or Path(value).is_dir():
        return value
    raise ValueError(f'Unknown backbone {value!r}; use {tuple(MODELS)} or a local model directory')


def base_model(dataset):
    if os.environ.get('VAER_BACKBONE'):
        return resolve_backbone()
    return os.environ.get(dataset.upper()+'_BASE_MODEL') or resolve_backbone()


def is_legacy_qwen(model_id):
    return str(model_id).rstrip('/').lower().endswith('qwen2.5-7b-instruct')


def is_gemma4(model_id):
    if 'gemma-4' in str(model_id).lower():
        return True
    config = Path(model_id)/'config.json'
    return config.is_file() and json.loads(config.read_text()).get('model_type') in ('gemma4', 'gemma4_text')


def require_runtime(model_id):
    if is_gemma4(model_id):
        import transformers
        if not hasattr(transformers, 'Gemma4ForCausalLM'):
            raise RuntimeError(f'{model_id} requires Transformers with Gemma4ForCausalLM support; installed {transformers.__version__}. Use a separate compatible environment; the current Qwen environment has not been modified.')


def generation_prompt(tokenizer, messages):
    kwargs=dict(tokenize=False, add_generation_prompt=True)
    try:
        text=tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        text=tokenizer.apply_chat_template(messages, **kwargs)
    # R1-Distill's template always opens <think>, ignoring enable_thinking.
    # Close it explicitly for the supervised, direct-label classification protocol.
    if text.endswith('<think>\n'):
        text += '</think>\n'
    return text


def configure_tokenizer(tokenizer, model_id):
    tokenizer._vaer_backbone_id = str(model_id)
    tokenizer._vaer_native_template = not is_legacy_qwen(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer._vaer_native_template and not tokenizer.chat_template:
        raise ValueError('Selected backbone must provide its official chat template')
    return tokenizer


def chat_tokenizer_kwargs(tokenizer):
    return {'add_special_tokens': False} if getattr(tokenizer, '_vaer_native_template', False) else {}


def evidence_marker_ids(tokenizer, marker, **kwargs):
    """Encode section headers in their real newline context, not sentence start."""
    name=getattr(tokenizer,'_vaer_backbone_id',getattr(tokenizer,'name_or_path','')).lower()
    if 'mistral' in name:
        prefix=tokenizer.encode('\n',add_special_tokens=False)
        combined=tokenizer.encode('\n'+marker,add_special_tokens=False)
        if combined[:len(prefix)]!=prefix:
            raise ValueError('Mistral newline tokenization is not prefix aligned')
        return combined[len(prefix):]
    return tokenizer.encode(marker,add_special_tokens=False)


def assistant_suffix(tokenizer):
    sentinel='VAER_ASSISTANT_RESPONSE_SENTINEL_8391'
    messages=[{'role':'user','content':'VAER user probe'}, {'role':'assistant','content':sentinel}]
    text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
    if text.count(sentinel)!=1:
        raise ValueError('Chat template must preserve assistant content exactly')
    return text.split(sentinel)[1]


def training_text(tokenizer, prompt, response):
    prefix=generation_prompt(tokenizer,[{'role':'user','content':prompt}])
    # Mistral's native assistant turn begins with a space. It changes the first
    # SentencePiece answer token (e.g. "anger" vs "▁anger") after [/INST].
    if prefix.endswith('[/INST]'):
        prefix += ' '
    return prefix+response+assistant_suffix(tokenizer)


def assistant_header_ids(tokenizer):
    sentinel='VAER_USER_SENTINEL_8391'
    prefix=generation_prompt(tokenizer,[{'role':'user','content':sentinel}])
    if prefix.count(sentinel)!=1:
        raise ValueError('Cannot identify native assistant header')
    return tokenizer.encode(prefix.split(sentinel)[1],add_special_tokens=False)


def mask_native_labels(tokenizer, ids, attention_mask):
    labels=ids.clone(); header=assistant_header_ids(tokenizer)
    for i, row in enumerate(ids.tolist()):
        found=None
        for start in range(len(row)-len(header)+1):
            if row[start:start+len(header)]==header:
                found=start+len(header);break
        if found is None:
            labels[i,:]=-100
        else:
            labels[i,:found]=-100
    labels[attention_mask==0]=-100
    return labels


def label_end_ids(tokenizer):
    if getattr(tokenizer,'_vaer_native_template',False):
        return tokenizer.encode(assistant_suffix(tokenizer).rstrip(),add_special_tokens=False)
    return [tokenizer.eos_token_id]


def validate_adapter(model_id, directory):
    path=Path(directory)/'adapter_config.json'
    if not path.is_file():
        raise FileNotFoundError(path)
    saved=json.loads(path.read_text()).get('base_model_name_or_path')
    if saved and str(saved).rstrip('/')!=str(model_id).rstrip('/'):
        raise ValueError(f'Adapter belongs to {saved!r}, selected backbone is {model_id!r}. Train a separate adapter for each backbone and pass its directory.')


def save_backbone_manifest(directory, model_id, tokenizer):
    import transformers
    Path(directory,'backbone_config.json').write_text(json.dumps(dict(base_model_id=str(model_id),transformers_version=transformers.__version__,prompt_protocol='legacy_qwen' if is_legacy_qwen(model_id) else 'native_direct_label',native_modal_encoders_used=False),indent=2)+'\n')


def check_weight_files(snapshot):
    """Check local weight completeness without allocating tensors or contacting HF."""
    snapshot=Path(snapshot)
    if not (snapshot/'config.json').is_file():
        raise FileNotFoundError(f'Missing {snapshot}/config.json; download/authenticate before training')
    weights=[]
    for name in ('model.safetensors.index.json','pytorch_model.bin.index.json'):
        path=snapshot/name
        if path.is_file():
            weights=sorted(set(json.loads(path.read_text())['weight_map'].values()))
            break
    if not weights:
        weights=[name for name in ('model.safetensors','pytorch_model.bin') if (snapshot/name).is_file()]
    if not weights:
        raise FileNotFoundError('No model weights/index found in local snapshot; download must finish before training')
    missing=[name for name in weights if not (snapshot/name).is_file() or (snapshot/name).stat().st_size==0]
    if missing:
        raise FileNotFoundError(f'Incomplete model weights: {missing}. Resume scripts/download_backbone.sh before training')
    return dict(weight_files=len(weights),weight_bytes=sum((snapshot/name).stat().st_size for name in weights))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',nargs='?',default=None)
    p.add_argument('--check-runtime',action='store_true')
    args=p.parse_args();resolved=resolve_backbone(args.model)
    if args.check_runtime:require_runtime(resolved)
    print(resolved)
