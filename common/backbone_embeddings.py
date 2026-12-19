

def tag_embeddings(embeddings, input_ids):
    embeddings._vaer_token_ids = input_ids
    return embeddings


def gemma_identity_hook(model, args, kwargs):
    embeddings=kwargs.get('inputs_embeds')
    if embeddings is not None and kwargs.get('per_layer_inputs') is None:
        ids=getattr(embeddings,'_vaer_token_ids',None)
        if ids is None:
            raise ValueError('Gemma4 VAER embeddings require original token IDs for PLE; use tag_embeddings before forwarding')
        if ids.shape != embeddings.shape[:2]:
            raise ValueError('Gemma4 PLE token IDs do not align with input embeddings')
        kwargs['per_layer_inputs']=model.model.get_per_layer_inputs(ids)
    return args,kwargs


def install_gemma_identity_hook(model):
    if getattr(model.config,'hidden_size_per_layer_input',0):
        model.register_forward_pre_hook(gemma_identity_hook,with_kwargs=True)
    return model
