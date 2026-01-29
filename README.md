Wykrywanie zapalenia płuc na podstawie zdjęć RTG (Pneumonia Detection)
Projekt realizowany w ramach przedmiotu "Zastosowanie sieci neuronowych" (WSZiB, 2026).
Celem projektu jest stworzenie i analiza modelu głębokiego uczenia (Deep Learning) służącego do automatycznej klasyfikacji zdjęć rentgenowskich klatki piersiowej w celu wspomagania diagnostyki medycznej.
📌 Definicja problemu
Problem zdefiniowano jako klasyfikację binarną obrazów medycznych:
• Klasa 0: Płuca zdrowe (Normal)
• Klasa 1: Zapalenie płuc (Pneumonia)
Automatyzacja tego procesu ma na celu wsparcie radiologów w procesie triażu pacjentów oraz redukcję błędów diagnostycznych wynikających ze zmęczenia człowieka.
🛠 Technologie i narzędzia
Projekt został zaimplementowany w języku Python, z wykorzystaniem środowiska Google Colab do obliczeń w chmurze.
Główne biblioteki:
• PyTorch & Torchvision: Budowa modelu, transformacje danych i obsługa sieci neuronowych.
• Torchmetrics: Obliczanie metryk oceny (Accuracy, Recall, Precision, F1).
• Pandas & NumPy: Przetwarzanie danych i operacje na macierzach.
📂 Zbiór danych
Wykorzystano publiczny zbiór danych "Chest X-Ray Images (Pneumonia)" dostępny na platformie Kaggle.
• Preprocessing: Obrazy przeskalowano do wymiarów 224x224 pikseli oraz znormalizowano.
• Augmentacja: Zastosowano losowe obroty i odbicia lustrzane dla zbioru treningowego, aby zwiększyć odporność modelu na przeuczenie.
🧠 Model (Transfer Learning)
W projekcie zastosowano architekturę ResNet18 (Residual Network).
• Wykorzystano technikę Transfer Learningu – model został wstępnie wytrenowany na zbiorze ImageNet.
• Zmodyfikowano ostatnią warstwę klasyfikującą (Fully Connected Layer), dostosowując ją do 2 klas wyjściowych.
📊 Wyniki i porównanie podejść
Zgodnie z wymaganiami projektu, przeprowadzono analizę porównawczą dwóch podejść treningowych.
Metryka
Podejście A (1 epoka)
Podejście B (4 epoki)
Wnioski
Accuracy
87.18%
83.01%
Spadek skuteczności (Overfitting)
Recall
0.8718
0.8301
Model krócej trenowany lepiej generalizuje
Precision
0.8718
0.8301
F1-Score
0.8718
0.8301
Wnioski: Eksperyment wykazał, że w przypadku Transfer Learningu wydłużenie czasu trenowania bez dodatkowej regularyzacji prowadzi do przeuczenia modelu (spadek wyników na zbiorze testowym mimo spadku funkcji kosztu na zbiorze treningowym). Najlepszy rezultat uzyskano w Podejściu A.
🚀 Jak uruchomić projekt?
1. Otwórz plik .ipynb w środowisku Google Colab.
2. Upewnij się, że posiadasz plik kaggle.json (klucz API) do pobrania danych.
3. Zainstaluj wymagane zależności:
4. Uruchom komórki w kolejności, aby pobrać dane, przetworzyć je i wytrenować model.
