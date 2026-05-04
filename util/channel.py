import numpy as np
import matplotlib.pyplot as plt


def get_max_beam(sample_arr):
    idx_flat = np.argmax(sample_arr)
    idx = np.unravel_index(idx_flat, sample_arr.shape)
    return (sample_arr[idx], idx, idx_flat)


def CN(variance, N):
    return (
        1 / np.sqrt(2) * (np.random.rand(N, 1) + (1j * np.random.rand(N, 1))) * variance
    )


def pilot_meas(f, w, H, P, variance):
    return np.pow(np.abs(np.sqrt(P) * np.conj(w) @ H @ f.T + CN(variance, 1)), 2)


def snr_proxy(f, w, H, P, variance):
    return P * np.pow(np.abs(np.conj(w) @ H @ f.T), 2) / variance


def ula_steer(phi, N):
    # phi.shape = [len(phi), 1]
    N_space = np.linspace(0, N - 1, N).reshape([1, N])
    return 1 / np.sqrt(N) * np.exp(1j * np.pi * N_space * np.sin(phi))


def geom_sparse_channel(N_t, N_r, L, a_l, theta_l, phi_l):
    H = np.zeros((N_t, N_r), dtype=np.complex128)
    for idx in range(0, L):
        H += (
            np.conj(ula_steer(theta_l[idx], N_t).T) @ ula_steer(phi_l[idx], N_r)
        ) * a_l[idx]
    return H.T * np.sqrt(N_t * N_r / L)


def choose_code(t, r, N_t, N_r):
    # we use pi/2 instead of 2pi because dual ULA design is doubly symmetrical
    # (ULA is already symmetrical in 0-180 and 180-360, but having a ULA transmitter AND receiver makes the whole system symmetrical in [0,90), [90,180), [180,270), and [270, 360).)
    # -> using pi/2 restriction avoids duplicates when choosing an evenly-spaced subset
    return (ula_steer(t / N_t * np.pi / 2, N_t), ula_steer(r / N_r * np.pi / 2, N_r))


def choose_code_fullrange(t, r, N_t, N_r):
    # we use pi/2 instead of 2pi because dual ULA design is doubly symmetrical
    # (ULA is already symmetrical in 0-180 and 180-360, but having a ULA transmitter AND receiver makes the whole system symmetrical in [0,90), [90,180), [180,270), and [270, 360).)
    # -> using pi/2 restriction avoids duplicates when choosing an evenly-spaced subset
    return (ula_steer(t / N_t * np.pi, N_t), ula_steer(r / N_r * np.pi, N_r))


def debug_pull_sample(channel, N_probes_t, N_probes_r):
    N_t, N_r, L, a_l, theta_l, phi_l, H, variance = (
        channel.N_t,
        channel.N_r,
        channel.L,
        channel.a_l,
        channel.theta_l,
        channel.phi_l,
        channel.H,
        channel.variance,
    )

    # a_l[:] = 0
    # a_l[0] = 1
    # theta_l[:] = (np.pi / 2) * 0.75
    # phi_l[:] = (np.pi / 2) * 0.75

    best_beams = np.zeros((N_t, N_r))
    for t in range(0, N_t):
        for r in range(0, N_r):
            (f, w) = choose_code(t, r, N_t, N_r)
            best_beams[(t, r)] = 20 * np.log10(snr_proxy(f, w, H, 1.0, 0.025))[0][0]
    # print(f"{best_beams}")

    sampled_beams = np.zeros((N_probes_t, N_probes_r, 3))

    for t in range(0, N_probes_t):
        for r in range(0, N_probes_r):
            t_interp = t / N_probes_t * N_t
            r_interp = r / N_probes_r * N_r
            (f, w) = choose_code_fullrange(t_interp, r_interp, N_t, N_r)
            sampled_beams[t, r, :] = [
                20 * np.log10(pilot_meas(f, w, H, 1.0, 0.25))[0][0],
                t_interp,
                r_interp,
            ]

    img = plt.imshow(sampled_beams[:, :, 0], extent=(0, 180, 0, 180))
    plt.title("Beampattern Symmetry in theta, phi")
    plt.ylabel("theta (deg)")
    plt.xlabel("phi (deg)")
    plt.show()

    (tm_val, true_max, _) = get_max_beam(best_beams)
    (_, sampled_max, _) = get_max_beam(sampled_beams[:, :, 0])
    sampled_max = sampled_beams[:][sampled_max][1:3]
    print(f"{true_max}={tm_val} \n{sampled_max}")


class Channel:
    def __init__(self, N_t, N_r, L):
        self.N_t = N_t
        self.N_r = N_r
        self.L = L

        self.a_l = CN(1.0, L)
        self.theta_l = np.random.rand(L, 1) * np.pi / 2
        self.phi_l = np.random.rand(L, 1) * np.pi / 2

        self.H = geom_sparse_channel(N_t, N_r, L, self.a_l, self.theta_l, self.phi_l)

        self.variance = np.random.rand(1, 1) * 0.5 + 0.1  # range [0.1,0.6)

        self.beam_snr = np.zeros((N_t, N_r))
        for t in range(0, N_t):
            for r in range(0, N_r):
                (f, w) = choose_code(t, r, N_t, N_r)
                self.beam_snr[(t, r)] = (snr_proxy(f, w, self.H, 1.0, self.variance))[
                    0
                ][0]


def pull_sample(channel, N_probes_t, N_probes_r):
    # a_l = np.random.rand(L, 1)

    N_t, N_r, L, a_l, theta_l, phi_l, H, variance = (
        channel.N_t,
        channel.N_r,
        channel.L,
        channel.a_l,
        channel.theta_l,
        channel.phi_l,
        channel.H,
        channel.variance,
    )
    # a_l = CN(1.0, L)
    # theta_l = np.random.rand(L, 1) * np.pi / 2
    # phi_l = np.random.rand(L, 1) * np.pi / 2

    # H = geom_sparse_channel(N_t, N_r, L, a_l, theta_l, phi_l)

    # variance = np.random.rand(1, 1) * 0.5 + 0.1  # range [0.1,0.6)

    # best_beams = np.zeros((N_t, N_r))
    # for t in range(0, N_t):
    #     for r in range(0, N_r):
    #         (f, w) = choose_code(t, r, N_t, N_r)
    #         best_beams[(t, r)] = 20 * np.log10(snr_proxy(f, w, H, 1.0, 0.01))[0][0]
    # print(f"{best_beams}")

    sampled_beams = np.zeros((N_probes_t, N_probes_r))

    # just for debug

    for t in range(0, N_probes_t):
        for r in range(0, N_probes_r):
            t_interp = round(t / N_probes_t * N_t)
            r_interp = round(r / N_probes_r * N_r)
            (f, w) = choose_code(t_interp, r_interp, N_t, N_r)
            sampled_beams[t, r] = pilot_meas(f, w, H, 1.0, variance)[0][0]

    # img = plt.imshow(sampled_beams[:, :, 0])
    # plt.show()

    (_, true_max, true_max_idx) = get_max_beam(channel.beam_snr)
    # (_, sampled_max) = get_max_beam(sampled_beams[:, :, 0])
    # sampled_max = sampled_beams[:][sampled_max][1:3]
    # print(f"{true_max}, {sampled_max}")

    return (sampled_beams, true_max, true_max_idx)


def pull_sample_random(channel, T):
    # a_l = np.random.rand(L, 1)

    N_t, N_r, L, a_l, theta_l, phi_l, H, variance = (
        channel.N_t,
        channel.N_r,
        channel.L,
        channel.a_l,
        channel.theta_l,
        channel.phi_l,
        channel.H,
        channel.variance,
    )
    # a_l = CN(1.0, L)
    # theta_l = np.random.rand(L, 1) * np.pi / 2
    # phi_l = np.random.rand(L, 1) * np.pi / 2

    # H = geom_sparse_channel(N_t, N_r, L, a_l, theta_l, phi_l)

    # variance = np.random.rand(1, 1) * 0.5 + 0.1  # range [0.1,0.6)

    # print(f"{best_beams}")

    sampled_beams = np.zeros((T, 3))

    # just for debug

    max_meas = -999.0
    max_pos = (0, 0)

    for t in range(0, T):
        t_interp = np.floor(np.random.rand(1)[0] * N_t)
        r_interp = np.floor(np.random.rand(1)[0] * N_r)
        (f, w) = choose_code(t_interp, r_interp, N_t, N_r)
        sampled_beams[t, :] = [
            pilot_meas(f, w, H, 1.0, variance)[0][0],
            t_interp,
            r_interp,
        ]
        if sampled_beams[t, 0] > max_meas:
            max_meas = sampled_beams[t, 0]
            max_pos = (t_interp, r_interp)

    # img = plt.imshow(sampled_beams[:, :, 0])
    # plt.show()

    # (_, true_max) = get_max_beam(best_beams)
    # (_, sampled_max) = get_max_beam(sampled_beams[:, :, 0])
    # sampled_max = sampled_beams[:][sampled_max][1:3]
    # print(f"{true_max}, {sampled_max}")

    return (sampled_beams, max_pos)
