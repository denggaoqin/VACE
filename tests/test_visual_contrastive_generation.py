import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from transformers import LogitsProcessorList, Qwen2Config, Qwen2ForCausalLM

from common.raw_audio import VisionAnchoredEvidenceRouter
from common.visual_contrastive import VisualContrastiveConfig
from common.visual_contrastive_generation import MissingVisualContrastiveProcessor, token_contrastive_kwargs
from test_visual_contrastive import CharacterTokenizer, pool, spans, render


class TokenContrastiveTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.tokenizer = CharacterTokenizer()
        self.tokenizer.padding_side = 'left'
        self.model = Qwen2ForCausalLM(Qwen2Config(vocab_size=130,hidden_size=16,
            intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,
            num_key_value_heads=2,pad_token_id=129,eos_token_id=129)).eval()
        self.model.audio_prompt_residual_projector = VisionAnchoredEvidenceRouter(
            audio_dim=3,hidden_size=16,bottleneck_dim=8)
        self.model.eval()
        self.config = VisualContrastiveConfig(enabled=True,mode='token')
        self.inputs = self.tokenizer(['Hi','Hello'])
        self.embeds = self.model.get_input_embeddings()(self.inputs['input_ids']).detach()
        self.rows = [dict(VCD_Generated_Steps=0,VCD_Local_Token_Changes=0) for _ in range(2)]

    def processor(self, available=(True,True), config=None):
        return MissingVisualContrastiveProcessor(self.model,self.embeds,self.inputs['attention_mask'],
            self.inputs['input_ids'].shape[1],available,config or self.config,self.rows)

    def test_alpha_zero_returns_no_hooks_and_exact_original_sequences(self):
        kwargs = token_contrastive_kwargs(self.model,self.tokenizer,['a','b'],self.rows,
            self.inputs['input_ids'].shape[1],config=replace(self.config,alpha=0),
            pool_descriptions=pool,build_spans=spans,render_prompt=render,scale=1.)
        self.assertEqual(kwargs,{})
        generation=dict(input_ids=self.inputs['input_ids'],inputs_embeds=self.embeds,
            attention_mask=self.inputs['attention_mask'],max_new_tokens=4,do_sample=False,pad_token_id=129)
        with torch.no_grad():
            expected=self.model.generate(**generation)
            actual=self.model.generate(**generation,**kwargs)
        self.assertTrue(torch.equal(actual,expected))

    def test_identical_branches_keep_original_greedy_generation(self):
        kwargs=dict(input_ids=self.inputs['input_ids'],inputs_embeds=self.embeds,
            attention_mask=self.inputs['attention_mask'],max_new_tokens=4,do_sample=False,pad_token_id=129)
        with torch.no_grad():
            expected=self.model.generate(**kwargs)
            actual=self.model.generate(**kwargs,logits_processor=LogitsProcessorList([self.processor()]))
        self.assertTrue(torch.equal(actual,expected))

    def test_degraded_cache_follows_selected_tokens_and_missing_face_is_identity(self):
        processor=self.processor(available=(True,False),config=replace(self.config,beta=1e-8))
        scores=torch.linspace(-.5,.5,130).repeat(2,1)
        processor(self.inputs['input_ids'],scores)
        chosen=torch.tensor([[65],[66]])
        ids=torch.cat([self.inputs['input_ids'],chosen],1)
        actual=processor(ids,scores)
        mask=torch.cat([self.inputs['attention_mask'],torch.ones_like(chosen)],1)
        positions=(mask.cumsum(-1)-1).clamp_min(0)
        with torch.no_grad():
            bad=self.model(input_ids=ids,attention_mask=mask,position_ids=positions,use_cache=False).logits[:,-1].float()
        expected=scores + self.config.alpha*(scores-bad)
        torch.testing.assert_close(actual[0],expected[0],atol=1e-5,rtol=1e-5)
        self.assertTrue(torch.equal(actual[1],scores[1]))
        self.assertEqual(self.rows[1]['VCD_Generated_Steps'],0)

    def test_finished_rows_are_not_contrasted(self):
        processor=self.processor()
        scores=torch.linspace(-.5,.5,130).repeat(2,1)
        processor(self.inputs['input_ids'],scores)
        ids=torch.cat([self.inputs['input_ids'],torch.tensor([[129],[65]])],1)
        actual=processor(ids,scores)
        self.assertTrue(torch.equal(actual[0],scores[0]))
        self.assertEqual(self.rows[0]['VCD_Generated_Steps'],1)

    def test_factory_uses_only_evidence_and_builds_a_token_hook(self):
        prompt='[Facial Expression]: smiles\n[Vocal Tone]: quiet\n[Current Dialogue]: Hi\nOutput:'
        row=dict(audio_desc='quiet',face_desc='smiles',raw_audio_emb=[.1,.2,.3],
                 has_raw_audio=True,has_face_evidence=True,True_Label='anger')
        kwargs=token_contrastive_kwargs(self.model,self.tokenizer,[prompt],[row],100,
            config=self.config,pool_descriptions=pool,build_spans=spans,render_prompt=render,scale=1.)
        self.assertIsInstance(kwargs['logits_processor'][0],MissingVisualContrastiveProcessor)
        self.assertEqual(row['VCD_Mode'],'token')

    def test_zero_sample_alpha_preserves_scores_without_plausibility_filter(self):
        self.rows[0]['VCD_Alpha']=0.
        self.rows[1]['VCD_Alpha']=.1
        processor=self.processor()
        scores=torch.linspace(-10,10,130).repeat(2,1)
        actual=processor(self.inputs['input_ids'],scores)
        self.assertTrue(torch.equal(actual[0],scores[0]))
        self.assertEqual(self.rows[0]['VCD_Generated_Steps'],0)
        self.assertEqual(self.rows[1]['VCD_Generated_Steps'],1)

    def test_adaptive_factory_scores_in_small_batches_and_uses_sample_alpha(self):
        prompt='[Facial Expression]: smiles\n[Vocal Tone]: quiet\n[Current Dialogue]: Hi\nOutput:'
        rows=[dict(audio_desc='quiet',face_desc='smiles',raw_audio_emb=[.1,.2,.3],
                   has_raw_audio=True,has_face_evidence=True) for _ in range(2)]
        cfg=replace(self.config,adaptive_alpha=True,batch_size=1)
        with patch('common.visual_contrastive_generation.score_full_labels', side_effect=[
            torch.tensor([[0.,0.]]),torch.tensor([[0.,0.]]),
            torch.tensor([[10.,-10.]]),torch.tensor([[-10.,10.]])]) as scoring:
            kwargs=token_contrastive_kwargs(self.model,self.tokenizer,[prompt]*2,rows,100,
                config=cfg,pool_descriptions=pool,build_spans=spans,render_prompt=render,scale=1.,
                labels=['joy','anger'])
        processor=kwargs['logits_processor'][0]
        self.assertEqual(scoring.call_count,4)
        self.assertEqual(rows[0]['VCD_Alpha'],0.)
        self.assertAlmostEqual(rows[1]['VCD_Alpha'],cfg.alpha)
        torch.testing.assert_close(processor.alphas,torch.tensor([0.,cfg.alpha]))

    def test_adaptive_factory_zero_max_skips_all_branch_scoring(self):
        rows=[dict(has_face_evidence=True)]
        with patch('common.visual_contrastive_generation.prepare_branch') as prepare:
            kwargs=token_contrastive_kwargs(self.model,self.tokenizer,['unused'],rows,10,
                config=replace(self.config,adaptive_alpha=True,alpha=0),
                pool_descriptions=pool,build_spans=spans,render_prompt=render,scale=1.)
        self.assertEqual(kwargs,{})
        self.assertEqual(rows[0]['VCD_JS'],0.)
        prepare.assert_not_called()


if __name__=='__main__':
    unittest.main()
