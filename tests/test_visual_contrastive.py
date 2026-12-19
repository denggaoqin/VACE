import json
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from common.raw_audio import VisionAnchoredEvidenceRouter, find_optional_bounded_content_spans
from common.visual_contrastive import (VisualContrastiveConfig, combine_scores,
    remove_visual_description, score_full_labels, prepare_branch, visual_contrastive_predictions,
    report_contrastive_comparison, adaptive_sample_alphas)


class CharacterTokenizer:
    eos_token_id = 129
    pad_token_id = 129  # Exercise EOS==PAD without dropping scored EOS targets.
    padding_side = 'right'

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def __call__(self, texts, **kwargs):
        sequences = [self.encode(s)[:kwargs.get('max_length', 10000)] for s in texts]
        width = max(map(len, sequences))
        ids, masks = [], []
        for s in sequences:
            n = width - len(s)
            ids.append([self.pad_token_id]*n+s if self.padding_side=='left' else s+[self.pad_token_id]*n)
            masks.append([0]*n+[1]*len(s) if self.padding_side=='left' else [1]*len(s)+[0]*n)
        return {'input_ids': torch.tensor(ids), 'attention_mask': torch.tensor(masks)}


def render(tokenizer, prompt):
    return prompt + '\nAssistant:'


def spans(tokenizer, ids):
    def bounded(a, b):
        return find_optional_bounded_content_spans(ids, tokenizer.encode(a), tokenizer.encode(b))
    return {'visual': bounded('[Facial Expression]:', '[Vocal Tone]:'),
            'audio': bounded('[Vocal Tone]:', '[Current Dialogue]:'),
            'text': bounded('[Current Dialogue]:', 'Output:')}


def pool(model, tokenizer, texts):
    values = tokenizer(texts)
    embeds = model.get_input_embeddings()(values['input_ids'])
    mask = values['attention_mask'].unsqueeze(-1)
    return (embeds * mask).sum(1) / mask.sum(1)


class ContrastiveTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(4)
        self.tokenizer = CharacterTokenizer()
        self.model = Qwen2ForCausalLM(Qwen2Config(vocab_size=130, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=2, pad_token_id=129, eos_token_id=129,
            attention_dropout=0)).eval()
        self.config = VisualContrastiveConfig(enabled=True)

    def test_config_off_ignores_stale_overrides_and_validates_enabled(self):
        with patch.dict(os.environ, {'VAER_VCD':'0','VAER_VCD_ALPHA':'bad'}, clear=True):
            self.assertFalse(VisualContrastiveConfig.from_env().enabled)
        for value in ['nan', '-1', 'inf']:
            with patch.dict(os.environ, {'VAER_VCD':'1','VAER_VCD_ALPHA':value}, clear=True):
                with self.assertRaises(ValueError): VisualContrastiveConfig.from_env()

    def test_visual_removal_preserves_other_evidence(self):
        text='History\n[Facial Expression]: smiling\n[Vocal Tone]: quiet\n[Current Dialogue]: hello'
        result=remove_visual_description(text)
        self.assertNotIn('smiling',result)
        self.assertTrue(result.endswith('[Vocal Tone]: quiet\n[Current Dialogue]: hello'))
        with self.assertRaises(ValueError): remove_visual_description('missing markers')

    def test_adaptive_js_gate_identity_boundaries_and_missing_faces(self):
        normal = torch.tensor([[0., 0.], [10., -10.], [10., -10.], [2., 0.]])
        bad = torch.tensor([[0., 0.], [-10., 10.], [-10., 10.], [1., 0.]])
        rows = [dict(has_face_evidence=v, True_Label='unused') for v in (True, True, False, True)]
        cfg = replace(self.config, adaptive_alpha=True, js_low=.01, js_high=.9)
        alpha = adaptive_sample_alphas(normal, bad, rows, cfg)
        self.assertEqual(float(alpha[0]), 0.)
        self.assertAlmostEqual(float(alpha[1]), cfg.alpha)
        self.assertEqual(float(alpha[2]), 0.)
        self.assertTrue(0 < float(alpha[3]) < cfg.alpha)
        final, _, _ = combine_scores(normal, bad, [True, True, False, True], cfg, alpha)
        torch.testing.assert_close(final[0], normal[0])
        torch.testing.assert_close(final[2], normal[2])
        # JS is symmetric and independent of labels/row identifiers.
        reversed_rows = [dict(has_face_evidence=v, True_Label='different') for v in (True, True, False, True)]
        reversed_alpha = adaptive_sample_alphas(bad, normal, reversed_rows, cfg)
        torch.testing.assert_close(alpha, reversed_alpha)

    def test_adaptive_config_threshold_validation(self):
        for low, high in [('0.2', '0.2'), ('nan', '1'), ('0', '1.1'), ('-1', '.1')]:
            with patch.dict(os.environ, {'VAER_VCD':'1', 'VAER_VCD_ADAPTIVE_ALPHA':'1',
                                        'VAER_VCD_JS_LOW':low, 'VAER_VCD_JS_HIGH':high}, clear=True):
                with self.assertRaises(ValueError): VisualContrastiveConfig.from_env()

    def test_label_adaptive_inference_records_diagnostics_and_ignores_gold(self):
        self.model.audio_prompt_residual_projector = VisionAnchoredEvidenceRouter(
            audio_dim=3, hidden_size=16, bottleneck_dim=8)
        self.model.eval()
        prompt='[Facial Expression]: smiles\n[Vocal Tone]: quiet\n[Current Dialogue]: Hi\nOutput:'
        evidence=dict(audio_desc='quiet', face_desc='smiles', raw_audio_emb=[.1,.2,.3],
                      has_raw_audio=True, has_face_evidence=True)
        cfg=replace(self.config, adaptive_alpha=True)
        results=[]
        for gold in ('joy', 'anger'):
            rows=[dict(evidence, True_Label=gold)]
            predictions=visual_contrastive_predictions(self.tokenizer,self.model,[prompt],rows,['joy','anger'],
                config=cfg,pool_descriptions=pool,build_spans=spans,render_prompt=render,scale=1.)
            self.assertTrue(0 <= rows[0]['VCD_Alpha'] <= cfg.alpha)
            self.assertTrue(0 <= rows[0]['VCD_JS'] <= 1)
            results.append((predictions, rows[0]['VCD_Alpha']))
        self.assertEqual(results[0],results[1])

    def test_alpha_zero_missing_evidence_and_plausibility(self):
        normal=torch.tensor([[-1.,-3.,-10.],[-2.,-1.,-9.]])
        bad=torch.tensor([[-2.,-1.,-100.],[-1.,-5.,-20.]])
        final, allowed, alpha=combine_scores(normal,bad,[True,False],self.config)
        self.assertTrue(torch.isneginf(final[0,2]))
        self.assertAlmostEqual(float(final[0,0]),-.7,places=5)
        torch.testing.assert_close(final[1],normal[1])
        final,_,_=combine_scores(normal,bad,[True,True],replace(self.config,alpha=0))
        torch.testing.assert_close(final,normal)

    def test_complete_label_scores_match_manual_likelihood_and_left_padding(self):
        tok=self.tokenizer;tok.padding_side='left'
        inputs=tok(['Hi','Hello'])
        embeddings=self.model.get_input_embeddings()(inputs['input_ids'])
        scores=score_full_labels(self.model,tok,embeddings,inputs['attention_mask'],['joy','anger'],self.config)
        for row,prompt in enumerate(['Hi','Hello']):
            for column,label in enumerate(['joy','anger']):
                ids=torch.tensor([tok.encode(prompt+label)+[tok.eos_token_id]])
                with torch.no_grad(): logits=self.model(input_ids=ids,use_cache=False).logits
                target=ids[:,len(prompt):]
                lp=F.log_softmax(logits[:,len(prompt)-1:-1].float(),-1).gather(-1,target.unsqueeze(-1)).mean()
                torch.testing.assert_close(scores[row,column],lp,atol=1e-5,rtol=1e-5)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_branches_remove_description_and_direct_anchor_without_gold_labels(self):
        self.model.audio_prompt_residual_projector=VisionAnchoredEvidenceRouter(
            audio_dim=3,hidden_size=16,bottleneck_dim=8,face_dim=4)
        self.model.eval()
        prompt='[Facial Expression]: smiles\n[Vocal Tone]: quiet\n[Current Dialogue]: Hi\nOutput:'
        evidence={'audio_desc':'quiet','face_desc':'smiles','raw_audio_emb':[.1,.2,.3],
                  'face_emb':[1.,2.,3.,4.],'has_face_evidence':True,'has_raw_audio':True}
        calls=[]
        def hook(module,args,kwargs): calls.append((args[2].clone(),kwargs['has_face']))
        handle=self.model.audio_prompt_residual_projector.register_forward_pre_hook(hook,with_kwargs=True)
        rows=[dict(evidence,True_Label='joy')]
        kwargs=dict(config=self.config,pool_descriptions=pool,build_spans=spans,render_prompt=render,scale=1.)
        a=visual_contrastive_predictions(self.tokenizer,self.model,[prompt],rows,['joy','anger'],**kwargs)
        self.assertFalse(calls[0][0].eq(0).all())
        self.assertTrue(calls[1][0].eq(0).all())
        self.assertEqual(calls[1][1],[False])
        self.assertEqual(self.tokenizer.padding_side,'right')
        changed=[dict(evidence,True_Label='anger')]
        b=visual_contrastive_predictions(self.tokenizer,self.model,[prompt],changed,['joy','anger'],**kwargs)
        self.assertEqual(a,b)
        self.assertEqual(rows[0]['VCD_Normal_Scores'],changed[0]['VCD_Normal_Scores'])
        self.assertIn(a[0],['joy','anger'])
        json.loads(rows[0]['VCD_Final_Scores'])
        handle.remove()

    def test_missing_face_rows_and_description_anchor(self):
        self.model.audio_prompt_residual_projector=VisionAnchoredEvidenceRouter(
            audio_dim=3,hidden_size=16,bottleneck_dim=8)
        self.model.eval()
        prompt='[Facial Expression]: unavailable\n[Vocal Tone]: quiet\n[Current Dialogue]: Hi\nOutput:'
        rows=[dict(audio_desc='quiet',face_desc='unavailable',raw_audio_emb=[0.,0.,0.],
                   has_face_evidence=False,has_raw_audio=False)]
        visual_contrastive_predictions(self.tokenizer,self.model,[prompt],rows,['joy','anger'],
            config=self.config,pool_descriptions=pool,build_spans=spans,render_prompt=render,scale=1.)
        self.assertEqual(rows[0]['VCD_Alpha'],0)
        self.assertEqual(rows[0]['VCD_Normal_Scores'],rows[0]['VCD_Degraded_Scores'])

    def test_description_anchor_is_zeroed_and_audio_preserved(self):
        self.model.audio_prompt_residual_projector=VisionAnchoredEvidenceRouter(
            audio_dim=3,hidden_size=16,bottleneck_dim=8)
        self.model.eval()
        prompt='[Facial Expression]: smiling\n[Vocal Tone]: quiet\n[Current Dialogue]: Hi\nOutput:'
        evidence=[dict(audio_desc='quiet',face_desc='smiling',raw_audio_emb=[1.,2.,3.],
                       has_face_evidence=True,has_raw_audio=True)]
        calls=[]
        def hook(module,args,kwargs):
            calls.append((args[0].clone(),args[1].clone(),args[2].clone(),kwargs['has_face']))
        handle=self.model.audio_prompt_residual_projector.register_forward_pre_hook(hook,with_kwargs=True)
        kwargs=dict(pool_descriptions=pool,build_spans=spans,render_prompt=render,scale=1.,config=self.config)
        prepare_branch(self.model,self.tokenizer,[prompt],evidence,degraded=False,**kwargs)
        prepare_branch(self.model,self.tokenizer,[prompt],evidence,degraded=True,**kwargs)
        handle.remove()
        torch.testing.assert_close(calls[0][0],calls[1][0])
        torch.testing.assert_close(calls[0][1],calls[1][1])
        self.assertFalse(calls[0][2].eq(0).all())
        self.assertTrue(calls[1][2].eq(0).all())
        self.assertEqual(calls[1][3],[False])

    def test_truncated_evidence_fails_instead_of_silent_contrast(self):
        self.model.audio_prompt_residual_projector=VisionAnchoredEvidenceRouter(
            audio_dim=3,hidden_size=16,bottleneck_dim=8)
        prompt='[Facial Expression]: smiling\n[Vocal Tone]: quiet\n[Current Dialogue]: Hi\nOutput:'
        with self.assertRaisesRegex(ValueError,'span missing'):
            prepare_branch(self.model,self.tokenizer,[prompt],[{}],degraded=False,
                pool_descriptions=pool,build_spans=spans,render_prompt=render,scale=1.,
                config=replace(self.config,max_prompt_tokens=1))

    def test_disabled_entries_keep_original_path(self):
        import iemocap_scl.test_iemocap_scl as iemocap
        import meld_audio_fixed.test_meld_audio_fixed as meld
        for entry in [iemocap,meld]:
            with patch.dict(os.environ,{'VAER_VCD':'0','VAER_VCD_ALPHA':'invalid'}), \
                 patch.object(entry,'visual_contrastive_predictions',side_effect=AssertionError('VCD must not run')):
                self.assertEqual(entry.generate_predictions(self.tokenizer,self.model,[],[]),[])

    def test_report_counts_corrections_and_damage_after_inference(self):
        rows=[{'VCD_Baseline_Pred':p} for p in ['joy','anger','joy']]
        result=report_contrastive_comparison(rows,['anger','anger','anger'],
                                           ['anger','joy','anger'],['joy','anger'])
        self.assertEqual(result['corrected_samples'],2)
        self.assertEqual(result['broken_samples'],1)
        self.assertEqual(result['changed_predictions'],3)


if __name__=='__main__': unittest.main()
