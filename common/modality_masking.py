
import re

TEXT_PLACEHOLDER='Utterance text is unavailable.'
AUDIO_PLACEHOLDER='Vocal information is unavailable.'


def replace_section(prompt,start,stop,content,newline=False):
    pattern=re.escape(start)+r'[\s\S]*?(?='+re.escape(stop)+')'
    def replacement(match):
        original=match.group(0)[len(start):]
        if original.strip():
            prefix=original[:len(original)-len(original.lstrip())]
            suffix=original[len(original.rstrip()):]
        else:
            prefix='\n' if newline else ' '
            suffix='\n\n'
        return start+prefix+content+suffix
    result,count=re.subn(pattern,replacement,prompt)
    if count!=1:raise ValueError(f'Expected exactly one bounded field: {start}')
    return result


def context_content(prompt,dataset):
    stop='[Current Utterance]:' if dataset=='iemocap' else '[Facial Expression]:'
    match=re.search(re.escape('[Context]:')+r'([\s\S]*?)(?='+re.escape(stop)+')',prompt)
    if not match:raise ValueError('Missing bounded context')
    return match.group(1).strip(),stop


def intervene(dataset,condition,prompt,evidence):
    evidence=dict(evidence)
    if condition not in ['no_audio','no_text']:raise ValueError('Unknown modality intervention')
    context,stop=context_content(prompt,dataset)
    if condition=='no_audio':
        # Historical prosodic descriptions are removed only inside context.
        context='\n'.join(re.sub(r'\s*\(vocal: [^\n]*\)\s*$','',line) for line in context.splitlines())
        prompt=replace_section(prompt,'[Context]:',stop,context,newline=dataset=='iemocap')
        vocal_stop='[Current Dialogue]:' if dataset=='meld' else 'Output exactly one of the following emotions:'
        prompt=replace_section(prompt,'[Vocal Tone]:',vocal_stop,AUDIO_PLACEHOLDER)
        evidence['audio_desc']=AUDIO_PLACEHOLDER
        evidence['raw_audio_emb']=[0.0]*len(evidence['raw_audio_emb'])
        evidence['has_raw_audio']=False
    else:
        if context not in ['Start of interaction.','Start of conversation.']:
            masked=[]
            for line in context.splitlines():
                prefix=re.match(r'\[utt\d+\]',line.strip())
                if prefix is None and dataset=='iemocap':
                    prefix=re.match(r'Speaker\s+[^:]+:',line.strip())
                vocal=line[line.index(' (vocal: '):] if ' (vocal: ' in line else ''
                masked.append((prefix.group(0)+' ' if prefix else '')+TEXT_PLACEHOLDER+vocal)
            context='\n'.join(masked)
        prompt=replace_section(prompt,'[Context]:',stop,context,newline=dataset=='iemocap')
        marker='[Current Utterance]:' if dataset=='iemocap' else '[Current Dialogue]:'
        end='[Facial Expression]:' if dataset=='iemocap' else 'Output exactly one of the following emotions:'
        content=TEXT_PLACEHOLDER
        if dataset=='iemocap':
            body=re.search(re.escape(marker)+r'([\s\S]*?)(?='+re.escape(end)+')',prompt)
            speaker=re.match(r'\[Speaker [^\]]+\]:',body.group(1).strip()) if body else None
            if speaker:content=speaker.group(0)+' '+content
        prompt=replace_section(prompt,marker,end,content,newline=dataset=='iemocap')
    return prompt,evidence

