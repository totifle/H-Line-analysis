import numpy as np
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
import struct

# params
FICHIER_IQ_SUN = "sun2.sdriq"
FICHIER_IQ_BG = "void2.sdriq"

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
sun_meta = read_metadata(FICHIER_IQ_SUN)
bg_meta = read_metadata(FICHIER_IQ_BG)

print(f"Sample Rate: bg: {bg_meta['sample_rate']} sun: {sun_meta['sample_rate']} Hz")
print(f"Center freq: bg: {bg_meta['center_frequency']} sun: {sun_meta['center_frequency']} Hz")
print(f"Sample size: bg: {bg_meta['sample_size']} sun: {sun_meta['sample_size']} bytes")


if(sun_meta['sample_rate'] != bg_meta['sample_rate'] or sun_meta['center_frequency'] != bg_meta['center_frequency'] or sun_meta['sample_size'] != bg_meta['sample_size']):
    raise ValueError("Les fichiers doivent avoir les mêmes metadonnees (sample rate, center freq, sample size)")

# parametre finaux selon metadata
FS = sun_meta['sample_rate']
SAMPLE_SIZE = sun_meta['sample_size']

if SAMPLE_SIZE == 16:
        config = {"dtype": np.int16, "scale": 0xFFFF}
elif SAMPLE_SIZE == 24:
    config = {"dtype": np.int32, "scale": 0xFFFFFF}
else:
    raise Exception(f"Sample rate {SAMPLE_SIZE} is not supported")
sun = read_file(FICHIER_IQ_SUN, config)
bg = read_file(FICHIER_IQ_BG, config)
if len(sun) % 2 != 0:
    sun = sun[:-1]

if len(bg) % 2 != 0:
    bg = bg[:-1]




# Séparation I / Q
SUN_I = sun[0::2].astype(np.float32)
SUN_Q = sun[1::2].astype(np.float32)

BG_I = bg[0::2].astype(np.float32)
BG_Q = bg[1::2].astype(np.float32)

# Signal complexe
sun_iq = SUN_I + 1j * SUN_Q
bg_iq = BG_I + 1j * BG_Q

print(f"Nombre d'échantillons IQ sun : {len(sun_iq)}")
print(f"Nombre d'échantillons IQ bg : {len(bg_iq)}")


# ===================== FILTRAGE =====================
print("Filtrage autour de 1420 MHz...")
b, a = butter(
    N=5,
    Wn=BANDWIDTH / (FS / 2),
    btype='low'
)
print("asdff")
sun_iq_filtered = filtfilt(b, a, sun_iq)
bg_iq_filtered = filtfilt(b, a, bg_iq)



# extraction de la partie choisi par ANALYSE_IQ (I, Q ou IQ)
if ANALYSE_IQ == 'I':
    SUN_I_1420 = np.real(sun_iq_filtered)
    BG_I_1420 = np.real(bg_iq_filtered)
elif ANALYSE_IQ == 'Q':
    SUN_I_1420 = np.imag(sun_iq_filtered)
    BG_I_1420 = np.imag(bg_iq_filtered)
elif ANALYSE_IQ == 'IQ':
    SUN_I_1420 = np.abs(sun_iq_filtered)
    BG_I_1420 = np.abs(bg_iq_filtered)
elif ANALYSE_IQ == 'IQ2':
    SUN_I_1420 = np.real(sun_iq_filtered)**2 + np.imag(sun_iq_filtered)**2
    BG_I_1420 = np.real(bg_iq_filtered)**2 + np.imag(bg_iq_filtered)**2

# decoupe du fichier en bloc de DUREE_MOYENNE secondes
samples_par_bloc = int(DUREE_MOYENNE * FS)
nb_blocs = len(SUN_I_1420) // samples_par_bloc

print(f"Calcul de la puissance sur {nb_blocs} blocs de {DUREE_MOYENNE} s")

puissances = []
TA = []
for i in range(nb_blocs):
    debut = i * samples_par_bloc
    fin = debut + samples_par_bloc
    bloc_sun = SUN_I_1420[debut:fin]
    bloc_bg = BG_I_1420[debut:fin]

    puissance_sun = np.mean(bloc_sun)
    puissance_bg = np.mean(bloc_bg)
    puissances.append([puissance_sun, puissance_bg])
    Y = puissance_sun/puissance_bg

    Tsys = (0.8-Y*10)/(Y-1)
    TA.append(Tsys*(puissance_sun/puissance_bg - 1))
    print(f"temperature antenne: {Tsys*(puissance_sun/puissance_bg - 1)}")
puissances = np.array(puissances)

mean_sun = np.mean(SUN_I_1420 ** 2)
mean_bg = np.mean(BG_I_1420 ** 2)
print(f"Puissance moyenne sun : {mean_sun:.2e}")
print(f"Puissance moyenne bg : {mean_bg:.2e}")
print(f"snr brut = {10 * np.log10(mean_sun / mean_bg):.2f} dB")

plt.plot(np.real(sun_iq[0:2000]), label="signal sun")
plt.plot(np.imag(sun_iq[0:2000]), label="signal sun")
plt.show()
plt.plot(puissances[:, 0], label='Puissance Sun (I^2)')
plt.plot(puissances[:, 1], label='Puissance BG (I^2)')
plt.xlabel('Bloc de 5 secondes')
plt.ylabel('Puissance moyenne (I^2)')
plt.title('Puissance moyenne toutes les 5 secondes')
plt.legend()
plt.grid()
plt.show()
# ===================== SAUVEGARDE =====================
#np.savetxt(
#    "puissance_I_1420MHz_30s.txt",
#    puissances,
#    header="Puissance moyenne (I^2) toutes les 30 secondes",
#)

print("Terminé ✅")
