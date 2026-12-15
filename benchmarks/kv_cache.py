"""Theoretical unsharded KV bytes; engine block allocation and overhead excluded."""
import argparse

def estimate(layers, kv_heads, head_dim, bytes_per_element, tokens):
    return 2 * layers * kv_heads * head_dim * bytes_per_element * tokens

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('layers', 'kv-heads', 'head-dim', 'bytes-per-element', 'tokens'):
        p.add_argument('--' + name, type=int, required=True)
    a = p.parse_args()
    print(estimate(a.layers, a.kv_heads, a.head_dim, a.bytes_per_element, a.tokens))
