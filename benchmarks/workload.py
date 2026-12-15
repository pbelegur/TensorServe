"""Deterministic workload shared by inference backends."""
import hashlib
import json
from pathlib import Path

def load(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if set(data)!={'version','prompt','max_tokens','sampling'} or data['version']!=1 or not isinstance(data['prompt'],str) or not data['prompt'] or type(data['max_tokens']) is not int or not 1<=data['max_tokens']<=2048 or data['sampling']!='greedy':
        raise ValueError('invalid workload manifest')
    canonical=json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')
    return data, hashlib.sha256(canonical).hexdigest()
