import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

root = "ds_test"

N_t = 64
N_r = 16
L = 3

from util.channel import pull_sample, Channel

import os


def gen_data(offset, n_samples, N_t, N_r, L, N_probes_t, N_probes_r):
    for n in range(0, n_samples):
        samples = np.zeros((n_samples, N_probes_t, N_probes_r))
        labels = np.zeros((n_samples, 1))

        channel = Channel(N_t, N_r, L)
        [sample, label, label_idx] = pull_sample(channel, N_probes_t, N_probes_r)

        samples[n, :, :] = sample
        labels[n] = label_idx

        newpath = f"{root}/{int(label_idx)}"
        if not os.path.exists(newpath):
            os.makedirs(newpath)
        image = Image.fromarray(samples[n, :, :])
        image.save(
            f"{root}/{int(label_idx)}/{n + offset}_{N_probes_t}x{N_probes_r}_x{label[0]}y{label[1]}.tif"
        )
    return (samples, labels)


from multiprocessing import Pool


# Python is not clever enough to allow passing lambdas to parpools. Too bad!
def gdm_128t(offset):
    gen_data(offset * 128, 128, N_t, N_r, L, 128, 32)


def gdm_64t(offset):
    gen_data(offset * 128, 128, N_t, N_r, L, 64, 16)


def gdm_32t(offset):
    gen_data(offset * 128, 128, N_t, N_r, L, 32, 8)


def gdm_16t(offset):
    gen_data(offset * 128, 128, N_t, N_r, L, 16, 4)


def gdm_8t(offset):
    gen_data(offset * 128, 128, N_t, N_r, L, 8, 2)


def gdm(offset):
    print(f"Generating batch {offset}")
    gdm_128t(offset)
    gdm_64t(offset)
    gdm_32t(offset)
    gdm_16t(offset)
    gdm_8t(offset)
    print(f"Batch {offset} saved")


def main():
    print("Hello from term-project!")

    with Pool(32) as p:
        p.map(gdm, range(0, 32))


if __name__ == "__main__":
    main()
