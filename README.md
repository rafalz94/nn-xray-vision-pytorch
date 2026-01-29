# Wykrywanie zapalenia płuc na podstawie zdjęć RTG (Pneumonia Detection)

---

## 📝 Wprowadzenie i cel projektu
Celem projektu jest praktyczne zastosowanie głębokich sieci neuronowych (Deep Learning) do wspomagania diagnostyki obrazowej. Projekt skupia się na **automatycznej klasyfikacji zdjęć rentgenowskich klatki piersiowej** w celu wykrycia zapalenia płuc.

Rozwiązanie ma na celu:
*   Wsparcie radiologów poprzez system "drugiej opinii".
*   Przyspieszenie triażu pacjentów w sytuacjach dużego obciążenia służby zdrowia.
*   Zminimalizowanie błędów diagnostycznych wynikających ze zmęczenia człowieka.

## 🚩 Definicja problemu
Zgodnie z założeniami projektowymi, problem zdefiniowano jako **klasyfikację binarną** obrazów:
*   **Klasa 0:** Płuca zdrowe (NORMAL)
*   **Klasa 1:** Zapalenie płuc (PNEUMONIA)

Wykorzystano techniki uczenia nadzorowanego, gdzie model uczy się na podstawie etykietowanych danych treningowych.

## 🛠 Wykorzystane narzędzia i technologie
Projekt zrealizowano w języku **Python**, wykorzystując środowisko chmurowe **Google Colab** (dostęp do GPU).

**Główne biblioteki:**
*   **[PyTorch](https://pytorch.org/):** Framework do budowy i trenowania sieci neuronowych (wykorzystano moduł `torchvision`).
*   **[Torchmetrics](https://torchmetrics.readthedocs.io/):** Obliczanie metryk ewaluacyjnych (Accuracy, Precision, Recall, F1).
*   **Pandas & NumPy:** Manipulacja danymi i operacje na tensorach.
*   **Scikit-learn:** Wstępna analiza danych.

## 📂 Zbiór danych i Preprocessing
W projekcie wykorzystano publiczny zbiór danych: **[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)** dostępny na platformie Kaggle.

**Przygotowanie danych (Preprocessing):**
1.  **Skalowanie:** Wszystkie obrazy przeskalowano do wymiaru **224x224 pikseli** (wymóg modelu ResNet).
2.  **Normalizacja:** Zastosowano normalizację wg standardów ImageNet (średnia i odchylenie standardowe).
3.  **Augmentacja danych:** Aby zapobiec przeuczeniu, zbiór treningowy poddano losowym transformacjom:
    *   `RandomRotation(20)` – obrót do 20 stopni.
    *   `RandomHorizontalFlip()` – losowe odbicie lustrzane.

## 🧠 Szczegóły modelu (Transfer Learning)
Zastosowano architekturę **ResNet18** (Residual Network), wykorzystując technikę **Transfer Learningu**:
*   Pobrano wagi modelu wytrenowanego na zbiorze ImageNet.
*   Zmodyfikowano ostatnią warstwę w pełni połączoną (Fully Connected), dostosowując ją do 2 klas wyjściowych.
*   Funkcja kosztu: `CrossEntropyLoss`.
*   Optymalizator: `Adam` (learning rate = 0.001).

## 📊 Analiza wyników i porównanie podejść
Zgodnie z wymaganiami projektu, przeprowadzono eksperyment porównujący wpływ długości treningu na jakość modelu.

**Scenariusze testowe:**
*   **Podejście A:** Krótki trening (1 epoka).
*   **Podejście B:** Wydłużony trening (4 epoki) w celu precyzyjnego dostrojenia wag.

### Tabela wyników (Zbiór testowy)

| Metryka | Podejście A (1 epoka) | Podejście B (4 epoki) | Wniosek |
| :--- | :---: | :---: | :--- |
| **Accuracy (Dokładność)** | **87.18%** | 83.01% | Spadek skuteczności |
| **Recall (Czułość)** | **0.8718** | 0.8301 | Model A lepiej wykrywa chorobę |
| **Precision (Precyzja)** | **0.8718** | 0.8301 | |
| **F1-Score** | **0.8718** | 0.8301 | |

### Wnioski z eksperymentu
Analiza wykazała wystąpienie zjawiska **przeuczenia (overfitting)** w Podejściu B. Mimo że funkcja straty (Loss) na zbiorze treningowym spadła niemal do zera (`0.0044`), zdolność generalizacji modelu na nowych danych (zbiór testowy) pogorszyła się.

**Ostateczna konkluzja:**  
Dla zastosowanej metody Transfer Learningu na tym zbiorze danych, krótszy trening okazał się bardziej efektywny. Model osiągnął satysfakcjonującą dokładność **>87%** już w pierwszej fazie uczenia.

## 🚀 Instrukcja uruchomienia

1.  Otwórz notatnik w **Google Colab**.
2.  Wgraj plik `kaggle.json` (token API) do środowiska, aby pobrać dane.
3.  Zainstaluj brakujące zależności:
    ```bash
    !pip install torchmetrics
    ```
4.  Uruchom komórki w kolejności: Pobranie danych -> Preprocessing -> Definicja Modelu -> Trening -> Ewaluacja.
