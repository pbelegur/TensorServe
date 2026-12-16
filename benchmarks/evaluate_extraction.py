"""Evaluate exact key/value extraction through a running TensorServe gateway."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import httpx


def score(expected, actual):
    """Score exact, case-sensitive (type, value) pairs, including duplicates."""
    wanted = Counter((e['type'], e['value']) for e in expected)
    found = Counter((e['type'], e['value']) for e in actual)
    matches = wanted & found
    missing, extra = wanted - found, found - wanted
    def expand(counts):
        return [{'type': kind, 'value': value} for (kind, value), n in sorted(counts.items()) for _ in range(n)]
    return {'matched': sum(matches.values()), 'expected': sum(wanted.values()),
            'predicted': sum(found.values()), 'missing': expand(missing), 'extra': expand(extra),
            'exact': wanted == found}


def evaluate(cases, client, max_tokens):
    results = []
    for case in cases:
        record = {'id': case['id'], 'expected': case['expected']}
        try:
            response = client.post('/v1/extract', json={'text': case['text'], 'max_tokens': max_tokens})
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError('Invalid gateway response')
            if data.get('backend') != 'vllm':
                raise ValueError('Expected a real vllm backend, got ' + str(data.get('backend')))
            entities = data['result']['entities']
            if not isinstance(entities, list) or any(
                not isinstance(e, dict) or not isinstance(e.get('type'), str) or
                not isinstance(e.get('value'), str) for e in entities
            ):
                raise ValueError('Invalid entities response')
            record.update({'status': 'ok', 'model': data.get('model'), 'actual': entities,
                           'score': score(case['expected'], entities),
                           'values_not_in_source': [e for e in entities if not e['value'] or e['value'] not in case['text']]})
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            record.update({'status': 'error', 'error': str(exc)})
        results.append(record)
    successful = [r for r in results if r['status'] == 'ok']
    matched = sum(r['score']['matched'] for r in successful)
    predicted = sum(r['score']['predicted'] for r in successful)
    expected = sum(len(case['expected']) for case in cases)
    # Failed requests remain in the recall and exact-document denominators.
    return {'summary': {'documents': len(cases), 'successful_requests': len(successful),
                        'failed_requests': len(cases) - len(successful),
                        'exact_documents': sum(r['score']['exact'] for r in successful),
                        'matched_pairs': matched, 'expected_pairs': expected,
                        'predicted_pairs_from_successes': predicted,
                        'precision_on_successes': matched / predicted if predicted else None,
                        'recall_all_documents': matched / expected if expected else None},
            'cases': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--dataset', type=Path, default=Path(__file__).resolve().parents[1] / 'samples/extraction_evaluation.json')
    parser.add_argument('--output', type=Path, help='Write the same JSON report to this file')
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--timeout', type=float, default=90)
    parser.add_argument('--model-revision', help='Operator-declared model revision; not verified by the gateway')
    args = parser.parse_args()
    cases = json.loads(args.dataset.read_text(encoding='utf-8'))
    if not isinstance(cases, list) or not cases:
        parser.error('dataset must be a nonempty list of cases')
    headers = {'X-API-Key': os.environ.get('DOCINFER_API_KEY', '')}
    with httpx.Client(base_url=args.url.rstrip('/'), timeout=args.timeout, headers=headers) as client:
        report = evaluate(cases, client, args.max_tokens)
    report['dataset'] = str(args.dataset)
    report['dataset_sha256'] = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    report['recorded_at_utc'] = datetime.now(timezone.utc).isoformat()
    report['model_revision_declared'] = args.model_revision
    report['max_tokens'] = args.max_tokens
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + '\n'
    if args.output:
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')
    return 1 if report['summary']['failed_requests'] else 0


if __name__ == '__main__':
    sys.exit(main())
