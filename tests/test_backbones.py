import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from common.backbones import (MODELS, resolve_backbone, base_model, configure_tokenizer,
    generation_prompt, training_text, mask_native_labels, label_end_ids, validate_adapter,
    require_runtime, chat_tokenizer_kwargs, check_weight_files)
from common.backbone_embeddings import tag_embeddings, gemma_identity_hook
from common.raw_audio import VisionAnchoredEvidenceRouter
from test_visual_contrastive import CharacterTokenizer


class NativeTokenizer(CharacterTokenizer):
    chat_template='native test fixture'
    pad_token='~'
    eos_token='~'
    def __init__(self, family): self.family=family
    def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=False,**kwargs):
        if self.family=='deepseek':
            text='<BOS>'+''.join(('<User>' if r['role']=='user' else '<Assistant>')+r['content']+('~' if r['role']=='assistant' else '') for r in messages)
            return text+('<Assistant><think>\n' if add_generation_prompt else '')
        text='<BOS>'+''.join(f"<{r['role']}>\n"+r['content']+'<END>\n' for r in messages)
        return text+('<assistant>\n' if add_generation_prompt else '')


class BackboneTests(unittest.TestCase):
    def test_project_default_and_explicit_qwen_override(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(resolve_backbone(),MODELS['qwen'])
        with patch.dict(os.environ,{'VAER_BACKBONE':'qwen'},clear=True):
            self.assertEqual(resolve_backbone(),MODELS['qwen'])

    def test_partial_model_download_cannot_start_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with self.assertRaises(FileNotFoundError):check_weight_files(root)
            (root/'config.json').write_text('{}')
            with self.assertRaises(FileNotFoundError):check_weight_files(root)
            (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'a':'shard1.safetensors','b':'shard2.safetensors'}}))
            (root/'shard1.safetensors').write_bytes(b'test')
            with self.assertRaises(FileNotFoundError):check_weight_files(root)
            (root/'shard2.safetensors').write_bytes(b'test')
            self.assertEqual(check_weight_files(root)['weight_files'],2)

    def test_selector_and_stale_environment(self):
        with patch.dict(os.environ,{'VAER_BACKBONE':'llama','MELD_BASE_MODEL':'old'},clear=True):
            self.assertEqual(base_model('meld'),MODELS['llama'])
        self.assertEqual(resolve_backbone('deepseek'),MODELS['deepseek'])
        self.assertEqual(resolve_backbone('gemma'),'google/gemma-4-E4B-it')
        with self.assertRaises(ValueError):resolve_backbone('typo')

    def test_native_training_matches_inference_and_masks_prompt(self):
        for family in ('llama','deepseek','gemma'):
            t=configure_tokenizer(NativeTokenizer(family),MODELS[family])
            prefix=generation_prompt(t,[{'role':'user','content':'User joy is not the answer.'}])
            text=training_text(t,'User joy is not the answer.','anger')
            self.assertTrue(text.startswith(prefix+'anger'))
            if family=='deepseek':self.assertTrue(prefix.endswith('<think>\n</think>\n'))
            ids=torch.tensor([t.encode(text)])
            labels=mask_native_labels(t,ids,torch.ones_like(ids))
            active=labels[labels!=-100].tolist()
            decoded=''.join(chr(i) for i in active)
            self.assertTrue(decoded.startswith('anger'));self.assertNotIn('User',decoded)
            self.assertEqual(label_end_ids(t),t.encode('~' if family=='deepseek' else '<END>'))
            self.assertEqual(chat_tokenizer_kwargs(t),{'add_special_tokens':False})
            empty=torch.tensor([t.encode('Missing assistant header')])
            self.assertTrue((mask_native_labels(t,empty,torch.ones_like(empty))==-100).all())

    def test_qwen_legacy_tokenization_is_unchanged(self):
        t=configure_tokenizer(NativeTokenizer('qwen'),MODELS['qwen'])
        self.assertEqual(chat_tokenizer_kwargs(t),{})
        self.assertEqual(label_end_ids(t),[t.eos_token_id])

    def test_adapter_mismatch_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory,'adapter_config.json').write_text(json.dumps({'base_model_name_or_path':MODELS['qwen']}))
            validate_adapter(MODELS['qwen'],directory)
            with self.assertRaises(ValueError):validate_adapter(MODELS['llama'],directory)

    def test_gemma_ple_uses_original_ids_and_refuses_reverse_lookup(self):
        original=torch.tensor([[3,4,5]])
        received=[]
        def get(ids): received.append(ids);return ids.unsqueeze(-1).float()
        model=SimpleNamespace(model=SimpleNamespace(get_per_layer_inputs=get))
        embeds=tag_embeddings(torch.randn(1,3,8),original)
        _,kw=gemma_identity_hook(model,(),dict(inputs_embeds=embeds))
        self.assertIs(received[0],original);torch.testing.assert_close(kw['per_layer_inputs'],original.unsqueeze(-1).float())
        with self.assertRaises(ValueError):gemma_identity_hook(model,(),dict(inputs_embeds=embeds.clone()))
        _,kw=gemma_identity_hook(model,(),dict(input_ids=original))
        self.assertNotIn('per_layer_inputs',kw)

    def test_llama_embedding_injection_backpropagates(self):
        torch.manual_seed(9)
        model=LlamaForCausalLM(LlamaConfig(vocab_size=130,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,pad_token_id=129))
        router=VisionAnchoredEvidenceRouter(3,16,8,anchor_modality='visual')
        ids=torch.tensor([[10,11,12,13]])
        routed=router(torch.randn(1,3),torch.randn(1,16),torch.randn(1,16),has_face=[True])
        embeds=model.get_input_embeddings()(ids)+routed['audio_delta'][:,None,:]
        result=model(inputs_embeds=tag_embeddings(embeds,ids),labels=ids)
        self.assertTrue(torch.isfinite(result.loss));result.loss.backward()
        self.assertGreater(float(router.audio_to_delta.weight.grad.abs().sum()),0)


if __name__=='__main__':unittest.main()
