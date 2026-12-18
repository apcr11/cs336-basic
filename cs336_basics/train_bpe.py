import os
from typing import BinaryIO
import argparse
import regex
import re
from collections import Counter
from rich import print
import copy
from multiprocessing import Pool, TimeoutError
import heapq

def worker(
        input_path: str,
        special_tokens: list[str],
        start: int,
        end: int,
        PAT: str
) -> Counter[str]:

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

@profile
def train(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int
)-> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    
    assert vocab_size >= len(special_tokens) + 256, "Vocab size must be at least 256 plus the number of special tokens"

    vocab = {i: bytes([i]) for i in range(256)}
    merges = []
    special_tokens_in_bytes = [token.encode("utf-8") for token in special_tokens]

    for special_token_in_bytes in special_tokens_in_bytes:
        vocab[len(vocab)] = special_token_in_bytes 

    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, special_tokens_in_bytes)
        pre_token_cnt : Counter[tuple[bytes, ...]] = Counter()
        pre_token_string_cnt : Counter[str] = Counter()
      
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

        with Pool(processes = min(len(boundaries)-1, os.cpu_count())) as pool:
            para = []
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                para.append((input_path, special_tokens, start, end, PAT))

            pre_token_string_cnts = pool.starmap(worker,para)

        pre_token_string_cnt_sum : Counter[str] = Counter()
        for pre_token_string_cnt in pre_token_string_cnts:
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
        # print("token_tuple_to_pre_token:",token_tuple_to_pre_token)
        
        while len(vocab) < vocab_size:
            # max_freq = vocab_token_cnt.most_common(1)[0][1]
            # most_common_token_tuple_list = [item for item in vocab_token_cnt.most_common() if item[1] == max_freq]
            # most_common_token_tuple = most_common_token_tuple_list[0][0]
            # for i in range(len(most_common_token_tuple_list)):
            #     most_common_token_tuple = max(most_common_token_tuple,most_common_token_tuple_list[i][0])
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
                print("[yellow]no more new token couple,actual vocab size:{},demanded vocab size:{}[/yellow]\n".format(len(vocab),vocab_size))
                break

            most_common_token = most_common_token_tuple[0] + most_common_token_tuple[1]
            vocab[len(vocab)] = most_common_token
            merges.append(most_common_token_tuple)
            # print(len(vocab))

            # print("vocab_token_cnt:",vocab_token_cnt)
            # print("most_common_token:",most_common_token,"\n")
            # print("token_tuple_to_pre_token:",token_tuple_to_pre_token[most_common_token_tuple],"\n")

            # cnt = 0
            most_common_token_tuple_to_pre_token = token_tuple_to_pre_token[most_common_token_tuple].copy()
            token_couples_changed : set[tuple[bytes,bytes]] = set()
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

                # vocab_token_cnt.update(token_couples_new * pre_token_freq)
                # vocab_token_cnt.subtract(token_couples_old * pre_token_freq)

                for key in token_couples_old.keys():
                    token_tuple_to_pre_token[key].discard(pre_token)
                    if token_tuple_to_pre_token[key] == set():
                        del token_tuple_to_pre_token[key]
                        # print("{},{}".format(i,pre_token))
                for key in token_couples_new.keys():
                    if key in token_tuple_to_pre_token:
                        if not replaced_pre_token in token_tuple_to_pre_token[key]:
                            token_tuple_to_pre_token[key].add(replaced_pre_token)
                    else:
                        token_tuple_to_pre_token[key] = {replaced_pre_token}

            for k in token_couples_changed:
                if vocab_token_cnt[k] != 0:
                    heapq.heappush(vocab_token_max_heap, freq_token_tuple(vocab_token_cnt[k], k))

            #     print("token_tuple_to_pre_token afer pre_token {}".format(cnt))
            #     print("token_tuple_to_pre_token:",token_tuple_to_pre_token,"\n")
            #     cnt = cnt + 1
            # print("\n----------------------------out loop--------------------------\n")

    return(vocab,merges)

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

    # print("original_pre_token:",original_tuple)
    # print("token_couple_old:",token_couple_old)
    # print("token_couple_new:",token_couple_new)
    # print("replaced_pre_token:",tuple(replaced_pre_token_list))
    # print("\n")

    return(tuple(replaced_pre_token_list),token_couple_old,token_couple_new)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", help="file to process")
    parser.add_argument("vocab_size", type= int, help="file to process")
    parser.add_argument("--special_tokens", type= list[str], default = ["<|endoftext|>"], help="file to process")
    parser.add_argument("--num_processes", type= int, default = os.cpu_count(), help="file to process")
    args = parser.parse_args()

    train(args.input_path, args.vocab_size, args.special_tokens, args.num_processes)