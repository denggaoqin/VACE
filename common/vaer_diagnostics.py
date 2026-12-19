
import os

import torch

ROUTES = ('visual', 'text', 'audio')


def diagnostics_enabled():
    value = os.environ.get('VAER_DIAGNOSTICS', '0').strip().lower()
    if value not in {'0','1','false','true','off','on','no','yes'}:
        raise ValueError('VAER_DIAGNOSTICS must be boolean')
    return value in {'1','true','on','yes'}


class InjectionDiagnostics:
    def __init__(self, original, rows, deltas, spans, validity, *, prefix, gates=None, attention_mask=None):
        if len(rows) != original.shape[0]:
            raise ValueError('Diagnostic metadata must align with embedding batch')
        self.original = original.detach()
        self.rows, self.prefix = rows, prefix
        self.coverage = torch.zeros(original.shape[:2], dtype=torch.int32, device=original.device)
        self.spans = spans
        for i,row in enumerate(rows):
            row[prefix+'_Embedding_Dtype'] = str(original.dtype)
            for j,name in enumerate(ROUTES):
                key=prefix+'_'+name
                span_list=spans.get(name)
                span=span_list[i] if span_list is not None else None
                valid=bool(validity.get(name, torch.ones(original.shape[0],dtype=torch.bool))[i])
                matched=span is not None
                if matched and not 0 <= span[0] < span[1] <= original.shape[1]:
                    raise ValueError(f'Invalid diagnostic span for {name}: {span}')
                active=matched and valid and name in deltas
                row.update({key+'_Span_Matched':matched,key+'_Evidence_Valid':valid,
                            key+'_Span_Start':span[0] if matched else None,
                            key+'_Span_End':span[1] if matched else None,
                            key+'_Span_Tokens':span[1]-span[0] if matched else 0,
                            key+'_Applied':active,key+'_Changed':False,
                            key+'_Status':('not_matched' if not matched else 'evidence_unavailable' if not valid
                                           else 'route_absent' if name not in deltas else 'zero_effect'),
                            key+'_Gate':float(gates[i,j].detach().float()) if gates is not None else None,
                            key+'_Residual_L2':float(torch.linalg.vector_norm(deltas[name][i].detach().to(device=original.device,dtype=original.dtype).float())) if name in deltas else None,
                            key+'_Embedding_L2':None,key+'_Injected_L2':0.,
                            key+'_Injection_Ratio':None,key+'_Changed_Fraction':0.,
                            key+'_Padding_Tokens':int((attention_mask[i,span[0]:span[1]]==0).sum()) if matched and attention_mask is not None else None})
                if matched:
                    start,end=span
                    base=float(torch.linalg.vector_norm(original[i,start:end].detach().float()))
                    row[key+'_Embedding_L2']=base
                    row[key+'_Injection_Ratio']=0.

    @torch.no_grad()
    def record_step(self, name, index, span, before, after):
        start,end=span
        key=self.prefix+'_'+name
        delta=after.detach().float()-before.detach().float()
        magnitude=float(torch.linalg.vector_norm(delta))
        base=self.rows[index][key+'_Embedding_L2']
        self.rows[index].update({key+'_Injected_L2':magnitude,
                                key+'_Injection_Ratio':magnitude/max(base,1e-12),
                                key+'_Changed':magnitude>0,
                                key+'_Changed_Fraction':float(delta.ne(0).float().mean()),
                                key+'_Status':'injected' if magnitude>0 else 'zero_effect'})
        self.coverage[index,start:end]+=1

    @torch.no_grad()
    def finish(self, fused):
        for i,row in enumerate(self.rows):
            mask=self.coverage[i]>0
            base=float(torch.linalg.vector_norm(self.original[i,mask].float()))
            changed=float(torch.linalg.vector_norm(fused[i,mask].detach().float()-self.original[i,mask].float()))
            row.update({self.prefix+'_Total_Injected_L2':changed,
                        self.prefix+'_Total_Injection_Ratio':changed/max(base,1e-12) if bool(mask.any()) else None,
                        self.prefix+'_Total_Applied_Tokens':int(mask.sum()),
                        self.prefix+'_Total_Overlap_Tokens':int((self.coverage[i]>1).sum())})
