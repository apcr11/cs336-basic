from pathlib import Path
import json
from cs336_basics import common
import re
import regex
from collections.abc import Iterable,Iterator
import sys
class tokenizer:
    def __init__(
        self, 
        vocab : dict[int,bytes],
        merges : list[tuple[bytes,bytes]],
        special_tokens : list[str] | None=None
    ):
        self.vocab_int_to_bytes = vocab.copy()
        self.merges = merges.copy()
        self.special_tokens = special_tokens.copy() if special_tokens is not None else None
        self.vocab_bytes_to_int = {v:k for k,v in self.vocab_int_to_bytes.items()}
        if self.special_tokens is not None:
            for special_token in self.special_tokens:
                if special_token.encode() not in self.vocab_bytes_to_int:
                    max_int  = max(self.vocab_int_to_bytes)+1
                    self.vocab_int_to_bytes[max_int] = special_token.encode()
                    self.vocab_bytes_to_int[special_token.encode()] = max_int
        self.merge_rank : dict[tuple[bytes,bytes],int]= {}
        rank : int = 0
        for bytes_tuple in self.merges:
            self.merge_rank[bytes_tuple] = rank
            rank += 1
        self.cache : dict[str, tuple[int,...]] = {}

    @classmethod
    def from_files(cls, vocab_filepath : str, merges_filepath : str, special_tokens : list[str] | None=None):
        vocab_path = Path(vocab_filepath)
        merges_path = Path(merges_filepath)
        vocab : dict[int,bytes] = {}
        merges : list[tuple[bytes,bytes]] = []
        gpt2_byte_decoder = {v:k for k,v in common.gpt2_bytes_to_unicode().items()}

        with open(vocab_path,"r") as f:
            vocab_read : dict = json.load(f)
            for i in range(len(vocab_read)):
                vocab_int_list = []
                for byte in vocab_read[str(i)]:
                    vocab_int_list.append(gpt2_byte_decoder[byte])
                vocab[i] = bytes(vocab_int_list)

        with open(merges_path,"r") as f:
            merges_read : dict = json.load(f)
            for i in range(len(merges_read)):
                merges_int_list = []
                for byte in merges_read[i].split(" ")[0]:
                    merges_int_list.append(gpt2_byte_decoder[byte])
                tuple_bytes0 = bytes(merges_int_list)
                merges_int_list.clear()
                for byte in merges_read[i].split(" ")[1]:
                    merges_int_list.append(gpt2_byte_decoder[byte]) 
                tuple_bytes1 = bytes(merges_int_list)  
                merges.append(tuple([tuple_bytes0,tuple_bytes1]))

        return cls(vocab, merges, special_tokens)

    def encode(self, text:str) -> list[int]:
        if text == "":
            return []
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        pattern = ""
        if self.special_tokens is not None:
            pattern = "(" + "|".join(re.escape(special_token) for special_token in self.special_tokens) + ")"
        result = []
        for split in re.split(pattern, text) if pattern != "" else [text]:
            if self.special_tokens is not None and split in self.special_tokens:
                result.append(self.vocab_bytes_to_int[split.encode()])
            else:
                for pre_token_string in regex.finditer(PAT, split):
                    if pre_token_string.group() not in self.cache:
                        pre_token_list_int = str_to_list_int(pre_token_string.group(), self.vocab_bytes_to_int, self.merge_rank)
                        for pre_token_int in pre_token_list_int:
                            result.append(pre_token_int)
                        self.cache[pre_token_string.group()] = tuple(pre_token_list_int)
                    else:
                        pre_token_list_int = self.cache[pre_token_string.group()]
                        for pre_token_int in pre_token_list_int:
                            result.append(pre_token_int)
        return result

    def encode_iterable(self, iterable:Iterable[str]) -> Iterator[int]:
        end  = ""
        for sub_str in iterable:
            PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
            pattern = ""
            if self.special_tokens is not None:
                pattern = "(" + "|".join(re.escape(special_token) for special_token in self.special_tokens) + ")"
            str_without_end = ""
            split_list = re.split(pattern, end + sub_str) if pattern != "" else [sub_str]
            for i in range(len(split_list)):
                if i == len(split_list)-1:
                    end = split_list[i]
                else:
                    str_without_end += split_list[i]
            yield from self.encode(str_without_end)
        yield from self.encode(end)


def str_to_list_int(pre_token:str, vocab_bytes_to_int:dict[bytes,int], merge_rank:dict[tuple[bytes,bytes],int]) -> list[int]:
    pre_token_bytes = pre_token.encode("utf-8")
    pre_token_bytes_list = [pre_token_bytes[i:i+1] for i in range(len(pre_token_bytes))]

    while True :
        mergable = False
        pos = 0
        min_rank = sys.maxsize
        for i in range(len(pre_token_bytes_list)-1):
            if (pre_token_bytes_list[i],pre_token_bytes_list[i+1]) in merge_rank:
                mergable = True
                if merge_rank[(pre_token_bytes_list[i],pre_token_bytes_list[i+1])] < min_rank:
                    min_rank = merge_rank[(pre_token_bytes_list[i],pre_token_bytes_list[i+1])]
                    pos = i
        if not mergable: break
        pre_token_bytes_list[pos] = pre_token_bytes_list[pos]+pre_token_bytes_list[pos+1]
        del pre_token_bytes_list[pos+1]

    pre_token_merged_list:list[int] = []

    for pre_token_merged in pre_token_bytes_list:
        pre_token_merged_list.append(vocab_bytes_to_int[pre_token_merged])

    return pre_token_merged_list

if __name__ == "__main__":
    vocab_path = Path("/home/apcr/project/cs336/assignment1-basics/output/vocab_merging/TinyStoriesV2-GPT4-train-vocab.json")
    merges_path = Path("/home/apcr/project/cs336/assignment1-basics/output/vocab_merging/TinyStoriesV2-GPT4-train-merges.json")
    tokenizer.from_files(vocab_path, merges_path, ["<|endoftext|>"])
    pass
