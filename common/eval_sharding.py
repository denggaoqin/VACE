
import os


def shard_indices(total, count, rank, batch_size):
    if total < 0 or count < 1 or not 0 <= rank < count or batch_size < 1:
        raise ValueError('Invalid evaluation shard configuration')
    return [i for start in range(0,total,batch_size) if (start//batch_size)%count==rank
            for i in range(start,min(start+batch_size,total))]


def select_shard(prompts, labels, metadata, batch_size):
    count=int(os.environ.get('VAER_EVAL_SHARD_COUNT',os.environ.get('MELD_EVAL_SHARD_COUNT','1')))
    rank=int(os.environ.get('VAER_EVAL_SHARD_RANK',os.environ.get('MELD_EVAL_SHARD_RANK','0')))
    if count==1 and rank==0 and 'MELD_EVAL_SHARD_COUNT' not in os.environ and 'VAER_EVAL_SHARD_COUNT' not in os.environ:
        return prompts,labels,metadata
    if not len(prompts)==len(labels)==len(metadata):
        raise ValueError('Evaluation rows are misaligned')
    ids=shard_indices(len(prompts),count,rank,batch_size)
    if not ids:
        raise ValueError('Empty evaluation shard; use fewer GPUs')
    rows=[dict(metadata[i],Eval_Index=i,Eval_Total=len(prompts),Eval_Shard=rank) for i in ids]
    print(f'Evaluation shard {rank+1}/{count}: {len(ids)}/{len(prompts)} samples; original batches preserved')
    return [prompts[i] for i in ids],[labels[i] for i in ids],rows
