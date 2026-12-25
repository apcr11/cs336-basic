from collections import Counter
from multiprocessing import Process
import heapq
from tests import common
from collections.abc import Iterable,Iterator
import re
import regex

##2.2a

# test_string = "hello" # hello 你好 こんにちは 😀
# utf8_encoded = test_string.encode('utf-8')
# print(f"UTF-8 encoded: {utf8_encoded}")
# print(f"UTF-8 list: {list(utf8_encoded)}")
# print(f"UTF-8 length: {len(utf8_encoded)}")
# utf16_encoded = test_string.encode('utf-16-le')
# print(f"UTF-16 list: {list(utf16_encoded)}")
# print(f"UTF-16 length: {len(utf16_encoded)}")
# utf32_encoded = test_string.encode('utf-32-le')
# print(f"UTF-32 list: {list(utf32_encoded)}")
# print(f"UTF-32 length: {len(utf32_encoded)}")

##2.2b

# def decode_utf8_bytes_to_str_right(bytestring: bytes):
#     return bytestring.decode("utf-8")

# def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
#     return "".join([bytes([b]).decode("utf-8") for b in bytestring])

# print(decode_utf8_bytes_to_str_right("你好".encode("utf-8")))
# print(decode_utf8_bytes_to_str_wrong("你好".encode("utf-8")))

##2.2c

# for i in list("😀".encode("utf-8")):
#     print(i, format(i, "08b"))

# print(bytes([228, 189]).decode("utf-8"))

# PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# import regex
# print(regex.findall(PAT, "<|endoftext|>hello   world"))  #"hello   world"

# import re
# special_tokens = ["<|endoftext|>", "<|startoftext|>"]
# pattern = "|".join(re.escape(special_token) for special_token in special_tokens) 
# print(pattern)
# print(re.split(pattern, "<|endoftext|>hello <|startoftext|>  world<|startoftext|>"))  #"hello   world"
# print(regex.findall(PAT,""))

# pre_token = " the"
# initial_tuple = ()
# for i in range(len(pre_token)):
#     initial_tuple = initial_tuple + (bytes(pre_token[i], "utf-8"),)
# print(initial_tuple[3])

# list_tuple = [(b' ',1)]
# print(list_tuple[0][0])

# original_tuple = (b'a', b'a', b'a', b'a', b'a')
# merging_tuple = (b'a', b'a', b'a', b'a')
# replaced_tuple = []
# i = 0
# def pre_token_tuple_replace(original_tuple:tuple, merging_tuple) -> None:

#     assert len(merging_tuple) >= 1, "merging_tuple size must be positive"

#     replaced_list = []
#     i = 0
#     while i < len(original_tuple):
#         if original_tuple[i:i+len(merging_tuple)] == merging_tuple:
#             merging_bytes = b''
#             for j in range(len(merging_tuple)):
#                 merging_bytes = merging_bytes + merging_tuple[j]
#             replaced_list.append(merging_bytes)
#             i = i + len(merging_tuple)
#         else:
#             replaced_list.append(original_tuple[i])
#             i = i + 1
#         print(i,tuple(replaced_list))

# pre_token_tuple_replace(original_tuple,merging_tuple)


# token_tuple = (b'a',b'b')
# vocab_token_list = []
# vocab_token_list = vocab_token_list + ([token_tuple] * 3)
# print([token_tuple] * 3)
# print(vocab_token_list)
# print(tuple(vocab_token_list))

# token_tuple_to_pre_token = {(b'a',b'b'):[(b'a',b'b', b'a',b'b')]}
# pre_token = (b'a',b'b', b'a',b'b')
# token_tuple = (b'a',b'b')
# if not token_tuple in token_tuple_to_pre_token:
#     token_tuple_to_pre_token[token_tuple] = [pre_token]
# else:
#     token_tuple_to_pre_token[token_tuple].append(pre_token)
# print(token_tuple_to_pre_token)

# pre_token = (b'a',b'b', b'a',b'b')
# print(pre_token[1:4])

# c = Counter()
# pre_token = (b'a',b'b', b'a',b'b')
# merging_tuple = (b'b',b'a')
# most_common_token = pre_token[0] + pre_token[1]
# new_token = (pre_token[0] , merging_tuple[0] + merging_tuple[1])
# print(most_common_token)
# print(new_token)
# c.update([pre_token])
# print(c)
# c.subtract([pre_token] * 2)
# print(c)

# class freq_token_tuple:
#     def __init__(self,freq : int, token_tuple : tuple[bytes, bytes]):
#         self.freq = freq
#         self.token_tuple = token_tuple
#     def __lt__(self, other):
#         return (self.freq,self.token_tuple) >(other.freq,other.token_tuple)

# print(freq_token_tuple(1,(b'a',b'c')) < freq_token_tuple(1,(b'a',b'b')))

# test_list = []
# heapq.heapify(test_list)
# heapq.heappop(test_list)

# original_bytes = "你好".encode()
# gpt2_bytes_encoder = common.gpt2_bytes_to_unicode()
# print(gpt2_bytes_encoder)
# bytes_str = ""
# for sub in original_bytes:
#     bytes_str += gpt2_bytes_encoder[sub]
#     print(sub,gpt2_bytes_encoder[sub])
# print(bytes_str)
# import json
# from tests import common
# gpt2_byte_decoder = {v:k for k,v in common.gpt2_bytes_to_unicode().items()}
# with open("/home/apcr/project/cs336/assignment1-basics/output/vocab_merging/owt_train-vocab.json","r") as f:
#     vocab_read : dict = json.load(f)
#     vocab_decoded = dict()
#     for i in range(len(vocab_read)):
#         vocab_int_list = []
#         for byte in vocab_read[str(i)]:
#             vocab_int_list.append(gpt2_byte_decoder[byte])
#         vocab_decoded[i] = bytes(vocab_int_list)
# longest_lenth = 0
# longest_vocab = []
# for k,v in vocab_decoded.items():
#     if len(v)>longest_lenth:
#         longest_lenth = len(v)
#         longest_vocab.clear()
#         longest_vocab.append(v)
#     elif len(v)==longest_lenth:
#         longest_vocab.append(v)
# print(longest_vocab)

# test_bytes = "hello".encode("utf-8")
# test_bytes_list = [test_bytes[i:i+1] for i in range(len(test_bytes))]
# print(test_bytes_list)
# print(test_bytes_list[1],test_bytes_list[2])
# test_bytes_list[1] = test_bytes_list[1]+test_bytes_list[2]
# del test_bytes_list[2]
# print(test_bytes_list)
# special_tokens = ["<|endoftext|>"]
# text = "hello world<|endoftext|> hello <|endoftext|>"
# pattern = "(" + "|".join(re.escape(special_token) for special_token in special_tokens) + ")"
# print(pattern)
# splits = re.split(pattern, text)
# print(splits)

# PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
# for split in splits:
#     print(type(split))
#     if split in special_tokens:
#         print(split)
#     else:
#         for pre_token_string in regex.finditer(PAT, split):
#             print(pre_token_string.group())

# test_str = "你好"
# test_bytes = test_str.encode()
# print(test_bytes)
# test_bytes_list = [test_bytes[i:i+1] for i in range(len(test_bytes))]
# print(test_bytes_list)
# test_bytes_list[2] = test_bytes_list[2] + test_bytes_list[3]
# del test_bytes_list[3]
# print(test_bytes_list)
# for bytes in test_bytes_list:
#     print(bytes.decode())

test_str = "Héllò hôw <|endoftext|><|endoftext|> are ü? 🙃<|endoftext|>"
# special_tokens = ['<|endoftext|>','<|endoftext|><|endoftext|>']
special_tokens = ['<|endoftext|>']
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
pattern = "(" + "|".join(re.escape(special_token) for special_token in special_tokens) + ")"
split_list = re.split(pattern, test_str)
for split in split_list:
    print("")
    print(split)
    if split not in special_tokens:
        for pre_token in regex.finditer(PAT,split):
            print(pre_token.group())
            print(pre_token.group().encode())
