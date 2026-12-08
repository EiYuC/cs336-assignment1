"""Text splitting shared by BPE training and encoding."""

import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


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
