import numpy as np
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
import struct

import os
# params
FICHIER_IQ = "sun.2026-04-09T10_22_05_509.sdriq"


BANDWIDTH = 30000

DTYPE = np.int16
DUREE_MOYENNE = 5

# partie a analyer (I,Q , IQ ou IQ2)
ANALYSE_IQ = 'IQ2'
# =====================================================


print("Lecture du fichier IQ...")


def read_metadata(fichier):
    header = np.fromfile(fichier, dtype=np.uint8, count=32)

    (
        sample_rate,
        center_frequency,
        start_time_stamp,
        sample_size,
        filler,
        crc32,
    ) = struct.unpack("<IQQIII", header.tobytes())
    
    meta = dict(
        sample_rate=sample_rate,
        center_frequency=center_frequency,
        start_time_stamp=start_time_stamp,
        sample_size=sample_size,
        filler=filler,
        crc32=crc32,
    )

    return meta

def read_file(fichier, config):
    data = np.fromfile(fichier, dtype=config["dtype"], offset=32)
    float_data = data.astype(np.float32) / config["scale"]
    return float_data

# lecture des metadonnees    
file_meta = read_metadata(FICHIER_IQ)


print(f"Sample Rate: {file_meta['sample_rate']} Hz")
print(f"Center freq: {file_meta['center_frequency']} Hz")
print(f"Sample size: {file_meta['sample_size']} bytes")

# bande d’intérêt
f_min = 1_410_000_000
f_max = 1_430_000_000


# parametre finaux selon metadata
fs = file_meta['sample_rate']
SAMPLE_SIZE = file_meta['sample_size']
fc = file_meta['center_frequency']

if SAMPLE_SIZE == 16:
        config = {"dtype": np.int16, "scale": 0xFFFF}
elif SAMPLE_SIZE == 24:
    config = {"dtype": np.int32, "scale": 0xFFFFFF}
else:
    raise Exception(f"Sample rate {SAMPLE_SIZE} is not supported")
file = read_file(FICHIER_IQ, config)

if len(file) % 2 != 0:
    file = file[:-1]


# Séparation I / Q
FILE_I = file[0::2].astype(np.float32)
FILE_Q = file[1::2].astype(np.float32)


# Signal complexe
file_iq = FILE_I + 1j * FILE_Q

# ===== DÉCOUPAGE =====
samples_per_block = int(fs * DUREE_MOYENNE)
num_blocks = len(file_iq) // samples_per_block

for b in range(num_blocks):
    block = file_iq[b * samples_per_block:(b + 1) * samples_per_block]

    # ===== FFT =====
    fft_vals = np.fft.fftshift(np.fft.fft(block))
    freqs = np.fft.fftshift(np.fft.fftfreq(len(block), d=1/fs))

    # Conversion en fréquence absolue
    freqs_abs = freqs + fc

    # ===== FILTRAGE DE LA BANDE =====
    mask = (freqs_abs >= f_min) & (freqs_abs <= f_max) & (freqs_abs != 1420000000)

    if not np.any(mask):
        continue

    freqs_band = freqs_abs[mask]
    fft_band = np.abs(fft_vals[mask])

    # ===== DÉTECTION DU PIC =====
    peak_idx = np.argmax(fft_band)
    peak_freq = freqs_band[peak_idx]
    peak_power = fft_band[peak_idx]

    print(f"Bloc {b}: Pic à {peak_freq/1e6:.6f} MHz (amplitude={peak_power})")

    # (optionnel) plot
    plt.figure()
    plt.plot(freqs_band / 1e6, fft_band)
    plt.title(f"Bloc {b}")
    plt.xlabel("Fréquence (MHz)")
    plt.ylabel("Amplitude")
    plt.grid()
    output_path = os.path.join("sun2out", f"fft_bloc_{b:04d}.png")
    plt.savefig(fname=output_path, dpi=150)
    plt.close()
