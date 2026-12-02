from typing import NamedTuple
from .pretokenization_example import find_chunk_boundaries
from collections import Counter

import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class BPETokenizerResult(NamedTuple):
    vocab:dict[int,bytes]
    merges:list[tuple[bytes,bytes]]
    
    
def eliminate_special_token(chunk:str,pattern:str)->list[str]:
    parts = re.split(pattern,chunk)
    return parts

# assert eliminate_special_token(
#     "abA|BcdENDef", r"A\|B|END"
# ) == ["ab", "cd", "ef"]

def pre_tokenizer(input_bytes:str)->list[str]:
    # match.group(0) 取出每次匹配到的完整文本
    pre_tokenized_res = [match.group(0) for match in re.finditer(PAT,input_bytes)]
    # print(pre_tokenized_res)
    return pre_tokenized_res    
    
def BPE_merge():
    pass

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
        for start,end in zip(boundary_list[:-1], boundary_list[1:]):  
            f.seek(start)  
            chunk:str = f.read(end-start).decode("utf-8")  # chunk 暂时按照 str 来 eliminate special token
            parts:list[str] = eliminate_special_token(chunk,pattern)
            chunk_after_pre_tokenize:list[str] = []
            for p in parts:
                if p in special_tokens:
                    continue
                else:
                    chunk_after_pre_tokenize+=pre_tokenizer(p)
            
            for str_word in chunk_after_pre_tokenize:
                word_freq[tuple(str_word.encode("utf-8"))]+=1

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
    print(bpe_tokenizer_train("1.txt", 255+100, ["<|endoftext|>","<|sep|>"]))
