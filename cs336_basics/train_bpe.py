import os
from typing import BinaryIO
import argparse
import regex
import re
from collections import Counter

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_tokens: list[bytes],
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_tokens, list), "Must represent special token as a list of bytestrings"
    assert all(isinstance(token, bytes) for token in split_special_tokens), "All tokens must be bytestrings"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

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

def train(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int
)-> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    
    assert vocab_size >= len(special_tokens) + 256, "Vocab size must be at least 256 plus the number of special tokens"

    vocab = {i: bytes([i]) for i in range(256)}
    special_tokens_in_bytes = [token.encode("utf-8") for token in special_tokens]

    for special_token_in_bytes in special_tokens_in_bytes:
        vocab[len(vocab)] = special_token_in_bytes 

    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, special_tokens_in_bytes)
        pre_token_cnt = Counter()

        pattern = "|".join(re.escape(special_token) for special_token in special_tokens)        
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+| \s+(?!\S)| \s+| """

        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = str(f.read(end - start).decode("utf-8", errors="ignore"))
            for split in re.split(pattern, chunk):
                # print(regex.findall(PAT, split))
                # print(str2tuple(regex.findall(PAT, split)))
                # print(Counter(str2tuple(regex.findall(PAT, split))))
                pre_token_cnt.update(Counter(str2tuple(regex.findall(PAT, split))))

        vocab_token_list = []
        token_tuple_to_pre_token = dict()
        for (pre_token, freq) in pre_token_cnt.items():
            for i in range(len(pre_token)-1):
                token_tuple = (pre_token[i],pre_token[i+1])
                if not token_tuple in token_tuple_to_pre_token:
                    token_tuple_to_pre_token[token_tuple] = [pre_token]
                else: 
                    token_tuple_to_pre_token[token_tuple].append(pre_token)
                vocab_token_list = vocab_token_list + [token_tuple] * freq
        vocab_token_cnt = Counter(vocab_token_list)
        print(vocab_token_cnt)
        print(len(token_tuple_to_pre_token[(b' ',b'c')]))

        while len(vocab) < vocab_size:
            vocab[len(vocab)] = vocab_token_cnt.most_common(1)[0][0]

    pass


                
def str2tuple(pre_tokens:list[str]) -> list[tuple]:
    initial_tuples = []
    for pre_token in pre_tokens:
        initial_tuple_list = []
        for i in range(len(pre_token)):
            initial_tuple_list.append(pre_token[i].encode("utf-8"))
        # print(initial_tuple_list)
        initial_tuples.append(tuple(initial_tuple_list))
    return initial_tuples

def pre_token_tuple_replace(original_tuple:tuple, merging_tuple) -> None:

    assert len(merging_tuple) >= 1, "merging_tuple size must be positive"

    replaced_list = []
    i = 0
    while i < len(original_tuple):
        if original_tuple[i:i+len(merging_tuple)] == merging_tuple:
            merging_bytes = b''
            for j in range(len(merging_tuple)):
                merging_bytes = merging_bytes + merging_tuple[j]
            replaced_list.append(merging_bytes)
            i = i + len(merging_tuple)
        else:
            replaced_list.append(original_tuple[i])
            i = i + 1
        print(i,tuple(replaced_list))

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", help="file to process")
    parser.add_argument("vocab_size", type= int, help="file to process")
    parser.add_argument("--special_tokens", type= list[str], default = ["<|endoftext|>"], help="file to process")
    parser.add_argument("--num_processes", type= int, default = 1, help="file to process")
    args = parser.parse_args()

    print(train(args.input_path, args.vocab_size, args.special_tokens, args.num_processes))