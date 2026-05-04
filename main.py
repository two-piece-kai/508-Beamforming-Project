import numpy as np
import matplotlib.pyplot as plt


from util.net import MimoNet
from util.channel import (
    Channel,
    pull_sample_random,
    pull_sample,
    debug_pull_sample,  # noqa: F401
    get_max_beam,
)

import math


# config constants
N_t = 64
N_r = 16
L = 3
a_l = np.random.rand(L, 1)
theta_l = np.random.rand(L, 1) * np.pi * 2
phi_l = np.random.rand(L, 1) * np.pi * 2

n_samples = 16384

N_probes_t = 32
N_probes_r = 8


def plot_path_degredation(net, iters):

    x = [8, 16, 32, 64, 128]
    rate_max = np.zeros((5, 5))
    for idx, T in enumerate(x):
        for _ in range(0, iters):
            for L in range(1, 6):
                channel = Channel(N_t, N_r, L)
                ref_beams = channel.beam_snr
                [sample, label, _] = pull_sample(channel, T, int(T / 4))

                pred, pred_idx = net.predict_beam(sample)
                [_, snr_random] = pull_sample_random(channel, T)

                sampled_beams = sample.copy()

                snr_pred = ref_beams[int(pred[0]), int(pred[1])]

                max_sample, max_idx, _ = get_max_beam(sampled_beams)

                ml_rate = np.log2(1 + snr_pred)
                rate_max[idx, L - 1] += 0 if math.isnan(ml_rate) else ml_rate / len(x)

    for L in range(1, 6):
        (mx,) = plt.plot(x, rate_max[:, L - 1])
        mx.set_label(f"ML predicted (L={L})")

    plt.title("Achievable Rate vs T for L=1..5")
    plt.ylabel("Average achieved rate (128 attempts)")
    plt.xlabel("T in [8,16,32,64,128]")
    plt.legend()
    plt.show()


def plot_accuracy_v_snr(net, iters, ticks):

    accuracy_v_snr = np.zeros((ticks, 1))
    for idx, variance in enumerate(np.linspace(0.01, 7.99, ticks)):
        for _ in range(0, iters):
            channel = Channel(N_t, N_r, L)
            channel.variance = variance
            [sample, label, _] = pull_sample(channel, 32, int(32 / 4))

            pred, pred_idx = net.predict_beam(sample)

            if pred[0] == label[0] and pred[1] == label[1]:
                accuracy_v_snr[idx] += 1.0 / 32.0

    (bl,) = plt.plot(np.linspace(0.01, 7.99, ticks), accuracy_v_snr, "b-")
    bl.set_label("Evenly-spaced subset")

    plt.title("Accuracy vs noise variance (as proxy for SNR); T=32/R=8")
    plt.ylabel("Accuracy in 32 trials")
    plt.xlabel("Noise variance")
    plt.legend()
    plt.show()


def plot_snr_vs_T(net, iters):
    x = [8, 16, 32, 64, 128]
    rate_max = np.zeros((5, 1))
    rate_baseline = np.zeros((5, 1))
    rate_random = np.zeros((5, 1))
    rate_ml = np.zeros((5, 1))
    for idx, T in enumerate(x):
        for _ in range(0, iters):
            channel = Channel(N_t, N_r, L)
            ref_beams = channel.beam_snr
            [sample, label, _] = pull_sample(channel, T, int(T / 4))

            pred, pred_idx = net.predict_beam(sample)
            [_, snr_random] = pull_sample_random(channel, T)

            sampled_beams = sample.copy()

            snr_max, snr_pred, snr_random = (
                ref_beams[label[0], label[1]],
                ref_beams[int(pred[0]), int(pred[1])],
                ref_beams[int(snr_random[0]), int(snr_random[1])],
            )

            max_sample, max_idx, _ = get_max_beam(sampled_beams)

            max_rate = np.log2(1 + snr_max)
            bl_rate = np.log2(1 + max_sample)
            ml_rate = np.log2(1 + snr_pred)
            rand_rate = np.log2(1 + snr_random)
            rate_max[idx] += 0 if math.isnan(max_rate) else max_rate / len(x)
            rate_baseline[idx] += 0 if math.isnan(bl_rate) else bl_rate / len(x)
            rate_ml[idx] += 0 if math.isnan(ml_rate) else ml_rate / len(x)
            rate_random[idx] += 0 if math.isnan(rand_rate) else rand_rate / len(x)

    (mx,) = plt.plot(x, rate_max, "p-")
    mx.set_label("Theoretical Maximum")
    (bl,) = plt.plot(x, rate_baseline, "b-")
    bl.set_label("Evenly-spaced subset")
    (ml,) = plt.plot(x, rate_ml, "r-")
    ml.set_label("ML Predicted")
    (ra,) = plt.plot(x, rate_random, "g-")
    ra.set_label("Random Beams")
    plt.title("Achievable Rate vs T")
    plt.ylabel(f"Average achieved rate ({iters} attempts)")
    plt.xlabel("T in [8,16,32,64,128]")
    plt.legend()
    plt.show()


def main():
    # uncomment to generate beampattern plot
    # debug_pull_sample(Channel(256, 256, 3), 1024, 1024)

    net = MimoNet.load("model2-lin-prog.tch", 1024)
    plot_snr_vs_T(net, 4)
    plot_path_degredation(net, 4)
    plot_accuracy_v_snr(net, 4, 4)


if __name__ == "__main__":
    main()
