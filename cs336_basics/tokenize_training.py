from typing import NamedTuple
from .pretokenization_example import find_chunk_boundaries
from collections import Counter
import argparse
import json
import os

from multiprocessing import Pool
from pathlib import Path

import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class BPETokenizerResult(NamedTuple):
    vocab:dict[int,bytes]
    merges:list[tuple[bytes,bytes]]
    
    
def eliminate_special_token(chunk:str,special_tokens)->list[str]:
    if not special_tokens:
        return [chunk]
    ordered_tokens = sorted(special_tokens, key=len, reverse=True)
    pattern = f"({'|'.join(re.escape(t) for t in ordered_tokens)})"
    parts = re.split(pattern,chunk)
    return parts


def pre_tokenizer(input_bytes:str)->list[str]:
    # match.group(0) 取出每次匹配到的完整文本
    pre_tokenized_res = [match.group(0) for match in re.finditer(PAT,input_bytes)]
    # print(pre_tokenized_res)
    return pre_tokenized_res    
    
def BPE_merge():
    pass

def get_part_word_freq(input_path:str,start:int,end:int,special_token:list[str],pattern)->Counter[tuple[int,...]]:
    with open(input_path,"rb") as f:
        f.seek(start)
        chunk = f.read(end-start).decode("utf-8")
        parts:list[str] = eliminate_special_token(chunk,special_token)
        part_word_freq:Counter[tuple[int,...]] = Counter()
        for p in parts:
            if p in special_token:
                continue
            else:
                for str_word in pre_tokenizer(p):
                    part_word_freq[tuple(str_word.encode("utf-8"))]+=1
        return part_word_freq

def bpe_tokenizer_train\
    (input_path:str, vocab_size:int, special_tokens:list[str])-> BPETokenizerResult: 
    
    # init vocab
    vocab:dict[int,bytes] = {i:bytes([i]) for i in range(256)}
    for t in special_tokens:
        vocab[len(vocab)] = t.encode("utf-8")
    
    with open(input_path,"rb") as f: # 读取 bytes
        actual_vocab_size = 255
        num_processes = 4
        # byte格式 分 boundary
        # 用于并行
        boundary_list = find_chunk_boundaries(f,num_processes,split_special_token=b"<|endoftext|>")  
        
        # 制作eliminate_special_token 的 special_token pattern匹配
        pattern = f"({'|'.join(re.escape(t) for t in special_tokens)})"
        
        # 逐个chunk读入（按照boundary分）
        word_freq:Counter[tuple[int,...]] = Counter()
        pair_cnt:Counter[tuple[int,int],int] = Counter()  # id(vocab中) -> cnt
            
        tasks = [(input_path,start,end,special_tokens,pattern) for start,end in zip(boundary_list,boundary_list[1:])]
        
        if os.getenv("BPE_SERIAL") == "1":
            for task in tasks:
                word_freq.update(get_part_word_freq(*task))
        else:      
            with Pool(processes=num_processes) as pool:
                for part_word_freq in pool.starmap(get_part_word_freq,tasks):
                    word_freq.update(part_word_freq)

        for word,cnt in word_freq.items(): # word: bytes
            for i in range(len(word)-1):
                pair_cnt[(word[i],word[i+1])]+=cnt
        # print(word_freq)
        # print(pair_cnt)
        
        merges:list[tuple[bytes,bytes]]=[]
        while len(vocab) < vocab_size and pair_cnt:
            # max
            p,f = max(pair_cnt.items(), key = lambda kv: (kv[1], vocab[kv[0][0]],vocab[kv[0][1]]))
            merges.append(tuple([vocab[p[0]],vocab[p[1]]]))  # 更新merge
            new_token_id = len(vocab)
            vocab[new_token_id] = vocab[p[0]]+vocab[p[1]]  # vocab[new_index] = byte1+byte2
            
            # 更新 word_freq 中的 word
            affected_words = [word for word in word_freq.keys() if p in zip(word,word[1:])]
            # 上下traverse可以融合到一起
            for word in affected_words:
                word_cnt = word_freq.pop(word)

                # 删除原本的 tuple 中的 pair 贡献，全部都删掉
                for token_pair in zip(word,word[1:]):
                    pair_cnt[token_pair] -= word_cnt
                    if pair_cnt[token_pair] == 0:
                        del pair_cnt[token_pair]
                
                # 制作新的 word 
                new_word_token_list:list[int] = []
                i = 0
                while i<len(word):
                    if i<len(word)-1 and word[i] == p[0] and word[i+1] == p[1]:
                        new_word_token_list.append(new_token_id)
                        i+=2
                    else:
                        new_word_token_list.append(word[i])
                        i+=1
                new_word = tuple(new_word_token_list)
                word_freq[new_word]+=word_cnt
                for token_pair in zip(new_word,new_word[1:]):
                    pair_cnt[token_pair]+=word_cnt
                
        return BPETokenizerResult(vocab,merges)
                
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer and export its vocabulary and merges.")
    parser.add_argument("input_path", type=Path)
    parser.add_argument("vocab_size", type=int)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    vocab, merges = bpe_tokenizer_train(args.input_path, args.vocab_size, ["<|endoftext|>"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = args.output_dir / "vocab.json"
    merges_path = args.output_dir / "merges.txt"

    vocab_data = {token_id: token.hex() for token_id, token in vocab.items()}
    vocab_path.write_text(json.dumps(vocab_data, indent=2) + "\n", encoding="utf-8")
    with merges_path.open("w", encoding="utf-8") as f:
        for left, right in merges:
            f.write(f"{left.hex()} {right.hex()}\n")

    print(f"Saved {len(vocab)} vocabulary entries to {vocab_path}")
    print(f"Saved {len(merges)} merges to {merges_path}")
