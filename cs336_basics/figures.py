import matplotlib.pyplot as plt
import numpy as np    
from pathlib import Path
import json
import argparse

def window_average(array: np.array, window_length: int) -> np.array:
    averaged_array = np.array(array)
    for i in range(len(array)-window_length):
        averaged_array[i+window_length] = sum(array[i:i+window_length])/window_length
    return averaged_array


def train_bpe_log():
    file_path = Path("/home/apcr/project/cs336/assignment1-basics/output/vocab_merging/TinyStoriesV2-GPT4-train-log.json")

    with open(file_path) as f:
        log = json.load(f)

        x = np.array(range(1,len(log["consumed_time"])+1,1))
        consumed_time = np.array(log["consumed_time"])
        influenced_pretoken_nums = np.array(log["influenced_pretoken_nums"])

        step_consumed_time = np.array(log["consumed_time"])
        for i in range(len(consumed_time)-1):
            step_consumed_time[i+1] = consumed_time[i+1] - consumed_time[i]
        step_consumed_time_averaged = window_average(array=step_consumed_time, window_length=10)

        influenced_pretoken_nums_averaged = window_average(array=influenced_pretoken_nums, window_length=10)

        fig, (ax1, ax2) = plt.subplots(1,2,figsize=(8, 6))

        ax1.loglog(x[1:], step_consumed_time_averaged[1:], label = "step_consumed_time", lw = 2)
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")
        ax1.set_title("consumed_time")
        ax1.legend()
        ax2.loglog(x, influenced_pretoken_nums_averaged, label = "influenced_pretoken_nums", lw = 2)
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
        ax2.set_title("influenced_pretoken_nums")
        ax2.legend()

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_bpe_log", action="store_true", default = False, help="draw_train_bpe_log, default = False")
    args = parser.parse_args()

    if args.train_bpe_log:
        train_bpe_log()