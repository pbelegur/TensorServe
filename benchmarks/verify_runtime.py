"""Compare the live vLLM tokenizer to a locally loaded model tokenizer."""
import argparse
import json
import sys
from pathlib import Path
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import messages

SAMPLES = ('Synthetic report: two requests timed out.', 'Numbers 12345, unicode café and 🙂.')

def verify(client, url, model, tokenizer):
    model_response=client.get(url.rstrip('/')+'/v1/models'); model_response.raise_for_status()
    ids=[item.get('id') for item in model_response.json()['data']]
    if model not in ids: raise ValueError('requested model is not served')
    counts=[]
    for sample in SAMPLES:
        chat=messages(sample,'summarize')
        local=tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
        response=client.post(url.rstrip('/')+'/tokenize',json={'model':model,'messages':chat,'add_generation_prompt':True}); response.raise_for_status()
        remote=response.json()['tokens']
        if list(local)!=remote: raise ValueError('server tokenizer differs on verification sample')
        counts.append(len(remote))
    return {'served_model':model,'model_id':'verified','tokenizer':'sample_match_only','sample_token_counts':counts,'revision':'unverified_by_standard_api','precision':'unverified_by_standard_api','note':'Matching sample tokens does not establish tokenizer identity; model ID does not establish revision or weight precision.'}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--url',required=True); p.add_argument('--model',required=True); p.add_argument('--revision',required=True); p.add_argument('--output',required=True)
    a=p.parse_args()
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(a.model,revision=a.revision)
    with httpx.Client(timeout=30) as client: result=verify(client,a.url,a.model,tokenizer)
    result['requested_revision']=a.revision
    Path(a.output).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

if __name__=='__main__': main()
