import argparse
import pickle
from pathlib import Path
from time import perf_counter

from assignments.assignment1.cs336_basics.tokenize_training import bpe_tokenizer_train

def main():
    # 读入arg
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=Path)
    parser.add_argument("vocab_size", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    special_token = "<|endoftext|>"
    print(f"Training on {args.input_path} (vocab size {args.vocab_size})", flush=True)

    start = perf_counter()
    vocab, merges = bpe_tokenizer_train(
        str(args.input_path), args.vocab_size, [special_token]
    )
    elapsed = perf_counter() - start

    assert special_token.encode("utf-8") in vocab.values()
    assert len(vocab) == 257 + len(merges) <= args.vocab_size

    longest = max(vocab.values(), key=len)
    print(f"Training time: {elapsed:.2f} s")
    print(f"Vocabulary size: {len(vocab)}, merges: {len(merges)}")
    print(f"Longest token: {longest!r} ({len(longest)} bytes)")

    if args.output is not None:
        with args.output.open("wb") as output_file:
            pickle.dump((vocab, merges), output_file)
            
            
if __name__ == "__main__":
    main()