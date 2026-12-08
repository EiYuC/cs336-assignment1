import argparse
import json
from collections.abc import Iterable
from pathlib import Path

from .tokenize_training import eliminate_special_token, pre_tokenizer

def apply_bpe(
    word_bytes: bytes,
    merges: list[tuple[bytes, bytes]],
) -> list[bytes]:
    tokens = [word_bytes[i:i+1] for i in range(len(word_bytes))]
    
    while(len(tokens)>=2):
        pairs = set(zip(tokens,tokens[1:]))
        # 取出 merges 里面最前面的 merge
        pair_to_merge = next((p for p in merges if p in pairs),None)
        if pair_to_merge == None:
            break
        
        new_tokens = []
        i = 0
        while i<len(tokens):
            if i<len(tokens)-1 and tokens[i] == pair_to_merge[0] and tokens [i+1] == pair_to_merge[1]:
                new_tokens.append(tokens[i]+tokens[i+1])
                i+=2
            else:
                new_tokens.append(tokens[i])
                i+=1
        tokens = new_tokens
    return tokens



class Tokenizer():
    def __init__(self, vocab:dict[int,bytes],merges:list[tuple[bytes,bytes]],special_tokens:list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        
    @classmethod
    def from_files(
        cls,
        vocab_path: str | Path,
        merges_file_path: str | Path,
        special_tokens: list[str] | None = None,
    ):
        """Load the hex-encoded files written by the BPE training command."""
        with open(vocab_path, encoding="utf-8") as f:
            vocab = {int(token_id): bytes.fromhex(token) for token_id, token in json.load(f).items()}

        merges = []
        with open(merges_file_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    left, right = line.split()
                    merges.append((bytes.fromhex(left), bytes.fromhex(right)))
        return cls(vocab, merges, special_tokens)
    
    def encode(self,text:str) -> list[int]:
        # 构建 map: token -> id
        token_to_id:dict[bytes, int] = dict()
        for Id, token in self.vocab.items():
            token_to_id[token] = Id
        word_list_str:list[str] = []
        # 先对 text 进行 pretokenize
        text_parts = eliminate_special_token(text,self.special_tokens)
        for text_p in text_parts:
            if text_p in self.special_tokens:
                word_list_str.append(text_p)
            else:
                word_list_str+=pre_tokenizer(text_p)

        word_tokens_list:list[list[bytes]] = []
        for word_str in word_list_str:
            if word_str in self.special_tokens:
                word_tokens_list.append([word_str.encode("utf-8")])
            else:
                # 根据 merges，产出 每个word 的tokens 形式 组成的 list
                word_tokens_list.append(apply_bpe(word_str.encode("utf-8"),self.merges))
        
        encoded_text:list[int] = []
        for tokens in word_tokens_list:
            for token in tokens:
                encoded_text.append(token_to_id[token])

        return encoded_text

    def encode_iterable(self,iterable:Iterable[str])->Iterable[int]:
        for part_text in iterable:
            yield from self.encode(part_text)
    
    def decode(self,ids:list[int])->str:
        return b"".join(self.vocab[token] for token in ids).decode("utf-8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load a trained tokenizer and test an encode/decode round trip.")
    parser.add_argument("vocab_path", type=Path)
    parser.add_argument("merges_path", type=Path)
    parser.add_argument("text")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_files(args.vocab_path, args.merges_path, ["<|endoftext|>"])
    ids = tokenizer.encode(args.text)
    decoded = tokenizer.decode(ids)
    print(f"Token IDs: {ids}")
    print(f"Decoded: {decoded!r}")
    if decoded != args.text:
        raise SystemExit("Round trip: FAILED")
    print("Round trip: OK")
    
