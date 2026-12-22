import os
from typing import BinaryIO
import argparse
import regex
import re
from collections import Counter
from rich import print
from multiprocessing import Pool, get_context
import heapq
import time
from typing import overload, Literal
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from tests import common
from pathlib import Path
import json

def worker(
        arg_tuple: tuple[str, list[str], int, int, str]
) -> Counter[str]:

    input_path = arg_tuple[0]
    special_tokens = arg_tuple[1]
    start = arg_tuple[2]
    end = arg_tuple[3]
    PAT = arg_tuple[4]

    pre_token_string_cnt : Counter[str] = Counter()
    pattern = "|".join(re.escape(special_token) for special_token in special_tokens)

    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = str(f.read(end - start).decode("utf-8"))
        for split in re.split(pattern, chunk) if pattern != "" else [chunk]:
            for pre_token_string in regex.finditer(PAT, split):
                pre_token_string_cnt[pre_token_string.group()] += 1

    return pre_token_string_cnt

class freq_token_tuple:
    def __init__(self,freq : int, token_tuple : tuple[bytes, bytes]):
        self.freq = freq
        self.token_tuple = token_tuple
    def __lt__(self, other):
        return (self.freq,self.token_tuple) > (other.freq,other.token_tuple)
class training_log:
    def __init__(self):
        self.consumed_time : list[float] = list()
        self.influenced_pretoken_nums  : list[int] = list()

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_tokens: list[bytes],
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert all(isinstance(token, bytes) for token in split_special_tokens), "All tokens must be bytestrings"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    if split_special_tokens == []:
        return [0,file_size]

    num_chunks = 1 if not split_special_tokens else desired_num_chunks # If no special tokens, just return one chunk
    chunk_size = file_size // num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = -1
            for token in split_special_tokens:
                found_at = mini_chunk.find(token)
                if found_at != -1:
                    break
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


@overload
def train(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int, 
    enable_log: Literal[False]
)-> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]: ...
@overload
def train(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int,
    enable_log: Literal[True]
)-> tuple[dict[int, bytes], list[tuple[bytes, bytes]], training_log]: ...

# @profile
def train(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int,
    enable_log: bool = False
):
    
    assert vocab_size >= len(special_tokens) + 256, "Vocab size must be at least 256 plus the number of special tokens"

    vocab = {i: bytes([i]) for i in range(256)}
    merges = []
    special_tokens_in_bytes = [token.encode("utf-8") for token in special_tokens]

    for special_token_in_bytes in special_tokens_in_bytes:
        vocab[len(vocab)] = special_token_in_bytes 

    training_log_ = training_log()

    mp = get_context('forkserver')
    
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, special_tokens_in_bytes)
        pre_token_cnt : Counter[tuple[bytes, ...]] = Counter()
        pre_token_string_cnt_sum : Counter[str] = Counter()
      
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

        with mp.Pool(processes = min(len(boundaries)-1, os.cpu_count())) as pool:
            para = []
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                para.append((input_path, special_tokens, start, end, PAT))

            for pre_token_string_cnt in tqdm(pool.imap_unordered(worker,para), total=len(para), desc='Pre-tokenizing', disable= not enable_log):
                pre_token_string_cnt_sum.update(pre_token_string_cnt)

        for key,v in pre_token_string_cnt_sum.items():
            pre_token_encoded = key.encode("utf-8")
            initial_tuple_list = []
            for i in range(len(pre_token_encoded)):
                initial_tuple_list.append(pre_token_encoded[i:i+1])
            initial_tuple = tuple(initial_tuple_list)
            pre_token_cnt[initial_tuple] = v

        vocab_token_cnt :Counter[tuple[bytes,bytes]] = Counter()
        token_tuple_to_pre_token : dict[tuple[bytes,bytes],set[tuple[bytes, ...]]] = dict()
        vocab_token_max_heap : list[freq_token_tuple] = []
        heapq.heapify(vocab_token_max_heap)

        for pre_token, freq in pre_token_cnt.items():
            for i in range(len(pre_token)-1):
                token_tuple = (pre_token[i],pre_token[i+1])
                if not token_tuple in token_tuple_to_pre_token:
                    token_tuple_to_pre_token[token_tuple] = {pre_token}
                elif not pre_token in token_tuple_to_pre_token[token_tuple]: 
                    token_tuple_to_pre_token[token_tuple].add(pre_token)

                vocab_token_cnt[token_tuple] = vocab_token_cnt[token_tuple] + freq

        for token_tuple, freq in vocab_token_cnt.items():
            heapq.heappush(vocab_token_max_heap,freq_token_tuple(freq, token_tuple))

        has_initial_time = False

        with tqdm(total=vocab_size - len(vocab), desc='token couple merging', disable= not enable_log) as pbar:
            
            while len(vocab) < vocab_size:
                if len(vocab_token_max_heap) > 0:
                    max_freq_token_tuple = heapq.heappop(vocab_token_max_heap)
                else:
                    break

                while vocab_token_cnt[max_freq_token_tuple.token_tuple] != max_freq_token_tuple.freq and len(vocab_token_max_heap) > 0:
                    max_freq_token_tuple = heapq.heappop(vocab_token_max_heap)

                if vocab_token_cnt[max_freq_token_tuple.token_tuple] != max_freq_token_tuple.freq:
                    break

                most_common_token_tuple = max_freq_token_tuple.token_tuple

                if vocab_token_cnt[most_common_token_tuple] == 0:
                    break

                pbar.update()

                most_common_token = most_common_token_tuple[0] + most_common_token_tuple[1]
                vocab[len(vocab)] = most_common_token
                merges.append(most_common_token_tuple)

                most_common_token_tuple_to_pre_token = token_tuple_to_pre_token[most_common_token_tuple].copy()
                token_couples_changed : set[tuple[bytes,bytes]] = set()

                if not has_initial_time:
                    has_initial_time = True
                    initial_time = time.perf_counter()
                    training_log_.consumed_time.append(0.0)
                else:
                    training_log_.consumed_time.append(time.perf_counter() - initial_time)

                window_averaged = 0
                window_lenth = 5
                
                if len(training_log_.influenced_pretoken_nums) < window_lenth:
                    window_averaged = len(most_common_token_tuple_to_pre_token)
                else:
                    window_averaged = (sum(training_log_.influenced_pretoken_nums[-window_lenth:]) + len(most_common_token_tuple_to_pre_token)) / (window_lenth + 1)
                training_log_.influenced_pretoken_nums.append(window_averaged)
                # print("\n----------------------------in loop--------------------------\n")
                for pre_token in most_common_token_tuple_to_pre_token:

                    (replaced_pre_token,token_couples_old,token_couples_new) = pre_token_tuple_replace(pre_token,most_common_token_tuple)
                    pre_token_freq = pre_token_cnt.pop(pre_token)

                    pre_token_cnt[replaced_pre_token] += pre_token_freq

                    for k,freq in token_couples_old.items():
                        vocab_token_cnt[k] -= freq * pre_token_freq
                        if vocab_token_cnt[k] == 0:
                            del vocab_token_cnt[k]
                        if freq != token_couples_new[k]:
                            token_couples_changed.add(k)
                        
                    for k,freq in token_couples_new.items():
                        vocab_token_cnt[k] += freq * pre_token_freq
                        if freq != token_couples_old[k]:
                            token_couples_changed.add(k)

                    for key in token_couples_old.keys():
                        token_tuple_to_pre_token[key].discard(pre_token)
                        if token_tuple_to_pre_token[key] == set():
                            del token_tuple_to_pre_token[key]
                    for key in token_couples_new.keys():
                        if key in token_tuple_to_pre_token:
                            if not replaced_pre_token in token_tuple_to_pre_token[key]:
                                token_tuple_to_pre_token[key].add(replaced_pre_token)
                        else:
                            token_tuple_to_pre_token[key] = {replaced_pre_token}

                for k in token_couples_changed:
                    if vocab_token_cnt[k] != 0:
                        heapq.heappush(vocab_token_max_heap, freq_token_tuple(vocab_token_cnt[k], k))

        if len(vocab) < vocab_size:
            print("[yellow]no more new token couple,actual vocab size:{},demanded vocab size:{}[/yellow]\n".format(len(vocab),vocab_size))

            
    if not enable_log:
        return(vocab,merges)
    else:
        return(vocab,merges,training_log_)

def pre_token_tuple_replace(
        original_tuple:tuple[bytes, ...], 
        merging_tuple:tuple[bytes, bytes]) -> tuple[
        tuple[bytes], 
        Counter[tuple[bytes,bytes]], 
        Counter[tuple[bytes,bytes]]
]:

    assert len(merging_tuple) >= 1, "merging_tuple size must be positive"

    replaced_pre_token_list : list[bytes] = []
    token_couple_old : Counter[tuple[bytes,bytes]] = Counter()
    token_couple_new : Counter[tuple[bytes,bytes]] = Counter()

    i = 0
    while i < len(original_tuple):
        if i < len(original_tuple) - 1:
            token_couple_old[(original_tuple[i],original_tuple[i+1])] += 1
        if original_tuple[i:i+2] == merging_tuple:
            merging_bytes = b''
            merging_bytes = merging_tuple[0] + merging_tuple[1]
            replaced_pre_token_list.append(merging_bytes)
            i = i + 2
            if i < len(original_tuple):
                token_couple_old[(original_tuple[i-1],original_tuple[i])] += 1
        else:
            replaced_pre_token_list.append(original_tuple[i])
            i = i + 1

    for j in range(len(replaced_pre_token_list)-1):
        token_couple_new[(replaced_pre_token_list[j],replaced_pre_token_list[j+1])] += 1

    return(tuple(replaced_pre_token_list),token_couple_old,token_couple_new)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", help="input_path, example:tests/fixtures/corpus.en")
    parser.add_argument("vocab_size", type= int, help="vocab_size, example:1000")
    parser.add_argument("--special_tokens", type= str, nargs='*', default = ["<|endoftext|>"], help="special_tokens list, example: [\"<|endoftext|>\"] ")
    parser.add_argument("--num_processes", type= int, default = os.cpu_count(), help="num_processes, default = os.cpu_count()")
    parser.add_argument("--enable_log", action="store_true", default = False, help="enable_log, default = False")
    args = parser.parse_args()

    if args.enable_log:
        vocabs, merges, log = train(args.input_path, args.vocab_size, args.special_tokens, args.num_processes, args.enable_log)

        x = np.array(range(1,len(log.consumed_time)+1,1))
        y1 = np.array(log.consumed_time)
        y2 = np.array(log.influenced_pretoken_nums)

        fig, (ax1, ax2) = plt.subplots(1,2,figsize=(8, 6))

        ax1.plot(x, y1, label = "consumed_time", lw = 2)
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")
        ax1.set_title("consumed_time")
        ax1.legend()
        ax2.loglog(x, y2, label = "influenced_pretoken_nums", lw = 2)
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
        ax2.set_title("influenced_pretoken_nums")
        ax2.legend()

        plt.tight_layout()
        plt.show()

        input_path = Path(args.input_path)
        file_path = Path("/home/apcr/project/cs336/assignment1-basics/output/vocab_merging")
        vocab_path = file_path / (input_path.stem + "-vocab.json")
        merges_path = file_path / (input_path.stem + "-merges.json")

        gpt2_byte_encoder = common.gpt2_bytes_to_unicode()
        gpt2_byte_decoder = {v:k for k,v in common.gpt2_bytes_to_unicode().items()}

        with open(vocab_path,"w") as f:
            vocabs_json = dict()
            for num, vocab in vocabs.items():
                vocab_str = ""
                for byte in vocab:
                    vocab_str += gpt2_byte_encoder[byte]
                vocabs_json[num] = vocab_str
            json.dump(vocabs_json,f,ensure_ascii=False,indent=4)

        with open(vocab_path,"r") as f:
            vocab_read : dict = json.load(f)
            vocab_decoded = dict()
            for i in range(len(vocab_read)):
                vocab_int_list = []
                for byte in vocab_read[str(i)]:
                    vocab_int_list.append(gpt2_byte_decoder[byte])
                vocab_decoded[i] = bytes(vocab_int_list)

        print(vocabs==vocab_decoded)

        with open(merges_path,"w") as f:
            merges_json = list()
            for merge in merges:
                tuple_str0 = ""
                tuple_str1 = ""
                for byte in merge[0]:
                    tuple_str0 += gpt2_byte_encoder[byte]
                for byte in merge[1]:
                    tuple_str1 += gpt2_byte_encoder[byte]
                merges_json.append(tuple_str0+" "+tuple_str1)
            json.dump(merges_json,f,ensure_ascii=False,indent=4)

        with open(merges_path,"r") as f:
            merges_read : dict = json.load(f)
            merges_decoded = list()
            for i in range(len(merges_read)):
                merges_int_list = []
                for byte in merges_read[i].split(" ")[0]:
                    merges_int_list.append(gpt2_byte_decoder[byte])
                tuple_bytes0 = bytes(merges_int_list)
                merges_int_list.clear()
                for byte in merges_read[i].split(" ")[1]:
                    merges_int_list.append(gpt2_byte_decoder[byte]) 
                tuple_bytes1 = bytes(merges_int_list)  
                merges_decoded.append(tuple([tuple_bytes0,tuple_bytes1]))

        print(merges==merges_decoded)
    else:
        train(args.input_path, args.vocab_size, args.special_tokens, args.num_processes, args.enable_log)