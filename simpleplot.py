import numpy as np
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
import struct

# params
FICHIER_IQ = "sun1.sdriq"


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



# parametre finaux selon metadata
FS = file_meta['sample_rate']
SAMPLE_SIZE = file_meta['sample_size']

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

print(f"Nombre d'échantillons IQ : {len(file_iq)}")


# ===================== FILTRAGE =====================
print("Filtrage autour de 1420 MHz...")
b, a = butter(
    N=5,
    Wn=BANDWIDTH / (FS / 2),
    btype='low'
)
print("asdff")
file_iq_filtered = file_iq


# extraction de la partie choisi par ANALYSE_IQ (I, Q ou IQ)
if ANALYSE_IQ == 'I':
    SUN_I_1420 = np.real(file_iq_filtered)
    #BG_I_1420 = np.real(bg_iq_filtered)
elif ANALYSE_IQ == 'Q':
    SUN_I_1420 = np.imag(file_iq_filtered)
    #BG_I_1420 = np.imag(bg_iq_filtered)
elif ANALYSE_IQ == 'IQ':
    SUN_I_1420 = np.abs(file_iq_filtered)
    #BG_I_1420 = np.abs(bg_iq_filtered)
elif ANALYSE_IQ == 'IQ2':
    SUN_I_1420 = np.real(file_iq_filtered)**2 + np.imag(file_iq_filtered)**2
    #BG_I_1420 = np.real(bg_iq_filtered)**2 + np.imag(bg_iq_filtered)**2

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

    puissance_sun = np.mean(bloc_sun)
    puissances.append(puissance_sun)
    
   
puissances = np.array(puissances)

mean_sun = np.mean(SUN_I_1420 ** 2)
print(f"Puissance moyenne sun : {mean_sun:.2e}")

#plt.plot(np.real(file_iq[0:2000]), label="signal sun")
#plt.plot(np.imag(file_iq[0:2000]), label="signal sun")
#plt.show()
plt.plot(puissances, label='Puissance (I^2)')
plt.xlabel(f"Bloc de {DUREE_MOYENNE} secondes")
plt.ylabel('Puissance moyenne (I^2)')
plt.title(f"Puissance moyenne toutes les {DUREE_MOYENNE} secondes")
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
