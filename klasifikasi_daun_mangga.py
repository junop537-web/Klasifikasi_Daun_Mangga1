import os
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def augmentasi_gambar(img):
    """Fungsi untuk menghasilkan variasi gambar baru secara otomatis."""
    gambar_variasi = [img]  # Simpan gambar asli

    gambar_variasi.append(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))

    gambar_variasi.append(cv2.rotate(img, cv2.ROTATE_180))

    gambar_variasi.append(cv2.flip(img, 1))

    gambar_variasi.append(cv2.flip(img, 0))

    terang = cv2.convertScaleAbs(img, alpha=1.2, beta=20)
    gelap = cv2.convertScaleAbs(img, alpha=0.8, beta=-20)
    gambar_variasi.append(terang)
    gambar_variasi.append(gelap)

    return gambar_variasi


def ekstraksi_fitur_glcm(img):
    img_resized = cv2.resize(img, (200, 200))

    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    glcm = graycomatrix(
        gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True
    )

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]

    return [contrast, dissimilarity, homogeneity, energy, correlation]


def load_dataset_dengan_augmentasi(base_dir):
    X = []  
    y = [] 

    kategori = ['sehat', 'tidak_sehat']

    for label_index, nama_kategori in enumerate(kategori):
        folder_path = os.path.join(base_dir, nama_kategori)

        if not os.path.exists(folder_path):
            print(f'⚠️ Folder {folder_path} tidak ditemukan!')
            continue

        jumlah_foto_asli = 0
        jumlah_foto_setelah_augmentasi = 0

        for filename in os.listdir(folder_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(folder_path, filename)
                img = cv2.imread(image_path)

                if img is not None:
                    jumlah_foto_asli += 1

                    daftar_gambar_augmented = augmentasi_gambar(img)

                    for gambar in daftar_gambar_augmented:
                        fitur = ekstraksi_fitur_glcm(gambar)
                        X.append(fitur)
                        y.append(label_index)
                        jumlah_foto_setelah_augmentasi += 1

        print(
            f'  [+] Kategori {nama_kategori.upper()}: {jumlah_foto_asli} foto asli -> berkembang menjadi {jumlah_foto_setelah_augmentasi} foto.'
        )

    return np.array(X), np.array(y)


if __name__ == '__main__':
    path_dataset = 'dataset_mangga'

    print('=' * 50)
    print('PROSES PEMROSEAN DATASET & AUGMENTASI')
    print('=' * 50)

    X, y = load_dataset_dengan_augmentasi(path_dataset)

    if len(X) == 0:
        print(
            '\n❌ Dataset kosong! Silakan masukkan foto ke folder dataset_mangga/sehat dan dataset_mangga/tidak_sehat.'
        )
    else:
        print('\n' + '=' * 50)
        print('PELATIHAN & EVALUASI MODEL K-NN')
        print('=' * 50)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        knn = KNeighborsClassifier(n_neighbors=3)

        knn.fit(X_train, y_train)

        y_pred = knn.predict(X_test)
   
        akurasi = accuracy_score(y_test, y_pred)
        print(f'Total Seluruh Data Diproses : {len(X)} sampel')
        print(f'Jumlah Data Latih (Training): {len(X_train)} sampel')
        print(f'Jumlah Data Uji (Testing)  : {len(X_test)} sampel')
        print(f'\n🎯 AKURASI KLASIFIKASI K-NN : {akurasi * 100:.2f}%\n')

        print('Laporan Detail Klasifikasi:')
        print(
            classification_report(
                y_test, y_pred, target_names=['Sehat', 'Tidak Sehat']
            )
        )

        from sklearn.metrics import confusion_matrix
        print('Confusion Matrix:')
        print(confusion_matrix(y_test, y_pred)) 

        from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_fscore_support
        import matplotlib.pyplot as plt

        # Gambar 1: confusion matrix
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, display_labels=['Sehat', 'Tidak Sehat'])
        plt.title('Confusion Matrix K-NN')
        plt.savefig('confusion_matrix.png', dpi=200)
        plt.close()

        # Gambar 2: grafik performa
        p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        nama = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        nilai = [akurasi * 100, p * 100, r * 100, f * 100]
        plt.bar(nama, nilai)
        plt.ylim(0, 100)
        plt.ylabel('Persen (%)')
        plt.title('Performa Klasifikasi K-NN')
        for i, v in enumerate(nilai):
            plt.text(i, v + 1, f'{v:.2f}', ha='center')
        plt.savefig('grafik_performa.png', dpi=200)
        plt.close()

# =======================================================
# FUNGSI UNTUK MENGUJI 1 FOTO DAUN BARU
# =======================================================
def uji_foto_baru(path_foto_uji, model):
    img_uji = cv2.imread(path_foto_uji)

    if img_uji is None:
        print(f'❌ Gagal membaca foto: {path_foto_uji}. Pastikan nama & lokasi file benar!')
        return

    fitur = ekstraksi_fitur_glcm(img_uji)

    prediksi = model.predict([fitur])[0]

    label = 'SEHAT' if prediksi == 0 else 'TIDAK SEHAT'
    print('\n' + '=' * 40)
    print(f'📷 Hasil Pengujian Foto ({path_foto_uji}):')
    print(f'🍃 Status Daun Mangga : DAUN {label}')
    print('=' * 40)


uji_foto_baru('tes.jpeg', knn)  