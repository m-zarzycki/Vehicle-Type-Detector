# Vehicle Type Detector — detektor rodzaju pojazdów w ruchu ulicznym

**Zespół:** Z.. · grupa L2 · **Repozytorium:** https://github.com/m-zarzycki/Vehicle-Type-Detector
Sztuczna inteligencja — laboratorium · Collegium Da Vinci · rok akad. 2026/2027

## 1. Problem *(rubryka A)*

Zarządcy dróg i samorządy potrzebują wiedzieć, jakie pojazdy jeżdżą po ich drogach: ile jest samochodów osobowych, ciężarówek, autobusów, motocykli i karetek. Na tej podstawie planują przebudowy dróg, ustawiają sygnalizację i sprawdzają przestrzeganie zakazów wjazdu, a ręczne liczenie jest drogie i podatne na błędy. Nasz system rozpoznaje typ pojazdu ze zdjęcia, np. z kadru kamery przy drodze. **Wejście** to plik JPG lub PNG, na którym pojazd wypełnia większość kadru. **Wyjście** to jedna z pięciu klas wypisana w terminalu obok nazwy pliku: `Car` (osobowy), `Truck` (ciężarowy), `Bus` (autobus), `Motorcycle` (motocykl) albo `Ambulance` (karetka). System nie szuka pojazdów na zdjęciu, tylko zakłada, że pojazd jest już wycięty z kadru (zob. pkt 7).

## 2. Dlaczego SI i dlaczego ta technika *(B · 7 pkt)*

**Dlaczego nie zwykły algorytm.** Nie umiemy zapisać reguły, która z pikseli zdjęcia wyznaczy typ pojazdu. Reguły typu „długi i wysoki pojazd to autobus” zawodzą, bo ten sam pojazd na różnych zdjęciach ma inną wielkość, kąt i oświetlenie, a bywa też częściowo zasłonięty. Do tego jedna klasa obejmuje bardzo różne pojazdy: w klasie Truck są ciągniki siodłowe, cysterny, śmieciarki, furgony i pickupy. Zamiast pisać reguły ręcznie, pozwalamy modelowi nauczyć się granic między klasami na przykładach z etykietami.

**Dlaczego klasyczne uczenie maszynowe i SVM.** Mamy mało danych (894 wycinki do uczenia) i liczymy na zwykłym procesorze. SVM z jądrem RBF dobrze działa, gdy cech jest dużo (1280–2352), a przykładów mało. Szuka granicy z jak największym marginesem, co ogranicza przeuczenie. Uczenie samego SVM na gotowych cechach trwa ok. pół sekundy, a wynik da się powtórzyć co do cyfry.

**Co by się stało przy alternatywach:**
- **k-NN na surowych pikselach** sprawdziliśmy jako punkt odniesienia. Osiąga macro F1 tylko 0,237, bo odległość liczona piksel po pikselu mówi więcej o tle i jasności niż o kształcie pojazdu.
- **Sieć CNN uczona od zera** potrzebowałaby dziesiątek tysięcy zdjęć i karty graficznej. Przy 894 wycinkach nauczyłaby się ich na pamięć. Dlatego w karcie tematu głębokie sieci są poza zakresem.

**Cechy: najpierw HOG, potem MobileNet.** Zgodnie z kartą zaczęliśmy od cech HOG. Nawet po próbach poprawy HOG + SVM nie przekroczył macro F1 ok. 0,69–0,70 przy progu 0,75 (pkt 5). Sięgnęliśmy więc po plan awaryjny z karty (pkt 12), czyli cechy z gotowej sieci MobileNetV2. Sieć nie jest dotrenowywana i służy tylko jako stała funkcja, która zamienia obraz na wektor liczb. O klasie nadal decyduje SVM.

## 3. Dane *(B · 8 pkt)*

**Źródło.** [Vehicles-OpenImages](https://universe.roboflow.com/roboflow-gw7yv/vehicles-openimages/dataset/1), wersja 1, z serwisu Roboflow Universe. Autor: Jacob Solawetz, licencja [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zdjęcia pochodzą ze zbioru Open Images. Zbiór nie jest przechowywany w repozytorium (jak go pobrać, opisuje pkt 10).

**Rozmiar i format.** 1254 zdjęcia JPG 416×416 px, podzielone przez autorów na train (878), valid (250) i test (126). Do każdego zdjęcia należy plik tekstowy z ramkami w formacie YOLO: numer klasy oraz środek, szerokość i wysokość ramki jako ułamki wymiarów zdjęcia. Na jednym zdjęciu może być kilka pojazdów.

**Przygotowanie danych** (`../src/dataset.py`, `src/make_crops.py`):

1. **Usunięcie duplikatów.** Każde zdjęcie występuje w zbiorze dokładnie dwa razy, pod różnymi nazwami nadanymi przez Roboflow (`<nazwa>_jpg.rf.<hash>.jpg`), z identycznymi pikselami i etykietami. Rozpoznajemy je po części nazwy przed `.rf.` i zostawiamy pierwsze wystąpienie. Zostaje 627 unikalnych zdjęć: train 439, valid 125, test 63.
2. **Wycięcie pojazdów.** Każda ramka staje się osobnym obrazem, czyli wycinkiem. Odrzucamy ramki o krótszym boku poniżej 32 px, bo po powiększeniu są zbyt rozmyte. Z 1194 ramek powstaje 997 wycinków:

   | Klasa | train | valid | test | razem | odrzucone (< 32 px) |
   |---|--:|--:|--:|--:|--:|
   | Ambulance | 83 | 32 | 9 | 124 | 2 |
   | Bus | 89 | 23 | 18 | 130 | 11 |
   | Car | 341 | 93 | 51 | 485 | 166 |
   | Motorcycle | 94 | 23 | 15 | 132 | 8 |
   | Truck | 88 | 28 | 10 | 126 | 10 |
   | **Razem** | **695** | **199** | **103** | **997** | **197** |

3. **Nierówne klasy.** Car to ok. 49% wycinków, każda z pozostałych klas ok. 13%. Nie usuwamy ani nie kopiujemy przykładów, tylko nadajemy klasom wagi w SVM (pkt 4). W notatniku `../notebooks/proba_poprawy_hog_svm.ipynb` sprawdziliśmy, że wagi dają lepszy wynik niż oversampling i niż brak wag.
4. **Augmentacja.** Do części uczącej dodajemy odbicie lustrzane (w poziomie) każdego wycinka. Odbity pojazd nadal jest tym samym typem pojazdu.

**Podział na część uczącą i testową:**

- **Test** (63 unikalne zdjęcia, 103 wycinki) jest odłożony od początku projektu. Nie używają go trening, walidacja krzyżowa, dobór parametru C ani notatniki: `../src/train.py`, `src/tune.py` i notatniki wczytują wyłącznie train i valid.
- **Train + valid** (894 wycinki z 556 zdjęć) służą do 5-krotnej walidacji krzyżowej `StratifiedGroupKFold`. Zamiast jednego małego zbioru walidacyjnego każdy wycinek raz trafia do części walidacyjnej.
  - *Stratified*: w każdym foldzie proporcje klas są takie same jak w całym zbiorze.
  - *Group*: wszystkie wycinki z jednego zdjęcia trafiają do tego samego foldu. Pojazdy z jednego zdjęcia mają wspólne tło i oświetlenie, a często też ten sam typ (np. kilka aut na parkingu). Gdyby trafiły do różnych foldów, model byłby oceniany na scenie, którą już widział.
  - Odbicia lustrzane trafiają tylko do części uczącej foldu, nigdy do walidacyjnej.

**Dlaczego test nie „widzi” danych uczących.** Duplikat zawsze leży w tym samym podziale co oryginał, więc żadne zdjęcie testowe nie ma kopii w train ani valid, a duplikaty i tak usuwamy. Wycinek należy zawsze do tego samego podziału co jego zdjęcie, więc fragmenty jednego zdjęcia nie trafiają do różnych podziałów. Model i jego parametry wybieramy wyłącznie na podstawie walidacji krzyżowej na train + valid.

## 4. Rozwiązanie *(A · 10 pkt, B · 5 pkt)*

### Schemat działania

```
data/raw/  (zdjęcia + ramki YOLO)
   │  python -m src.make_crops   usunięcie duplikatów, wycięcie ramek ≥ 32 px
   ▼
data/crops/<split>/<klasa>/*.jpg
   │  python -m src.train
   ▼
wycinek ─► 224×224 RGB, normalizacja ImageNet ─► MobileNetV2 bez ostatniej warstwy ─► 1280 cech
                                                                                         │
                                                    StandardScaler ─► SVM (jądro RBF) ◄──┘
                                                                         │
                                                    models/vehicle_classifier.joblib
   │  python predict.py zdjecie.jpg
   ▼
zdjecie.jpg: Truck
```

1. **Przygotowanie danych** (`../src/make_crops.py`), opisane w pkt 3.
2. **Cechy** (`MobileNetTransformer` w `../src/features.py`). Cały wycinek skalujemy do 224×224 px bez przycinania, żeby nie uciąć przodu ani tyłu autobusu. Potem zamieniamy kolejność kanałów z BGR (OpenCV) na RGB i normalizujemy każdy kanał średnią i odchyleniem ze zbioru ImageNet. Obraz przechodzi przez MobileNetV2 z wagami z ImageNet, z której usunęliśmy ostatnią warstwę wybierającą jedną z 1000 klas ImageNet. Wynikiem jest 1280 liczb, czyli uśrednione aktywacje ostatniej warstwy konwolucyjnej (global average pooling).
3. **Standaryzacja** (`StandardScaler`). Każdą cechę sprowadzamy do średniej 0 i odchylenia 1: $z = (x - \mu) / \sigma$. Wartości $\mu$ i $\sigma$ liczymy tylko na danych uczących. Bez standaryzacji cechy o dużych wartościach zdominowałyby odległość w jądrze RBF.
4. **Klasyfikator** (`SVC` ze scikit-learn): SVM z jądrem RBF, opisany niżej.
5. **Wybór modelu** (`../src/train.py`). HOG + SVM i MobileNet + SVM oceniamy w tej samej walidacji krzyżowej co punkty odniesienia. Wygrywa model z wyższym macro F1. Uczymy go jeszcze raz na całym train + valid (razem z odbiciami to 1788 obrazów) i zapisujemy do `models/vehicle_classifier.joblib`.
6. **Predykcja** (`../predict.py`, `src/classifier.py`). Skrypt wczytuje zapisany potok (cechy → standaryzacja → SVM) i dla każdego podanego zdjęcia wypisuje klasę.

Ekstraktor cech niczego się nie uczy, więc cechy wycinka są takie same w każdym foldzie. Liczymy je raz dla wycinka i raz dla jego odbicia, a w foldach uczymy już tylko standaryzację i SVM.

### Algorytm SVM i jego podstawa matematyczna

Każdy wycinek to punkt $x \in \mathbb{R}^{1280}$ (wektor cech). SVM szuka granicy między klasami, która leży jak najdalej od najbliższych przykładów obu klas (maksymalny margines). Dla dwóch klas $y \in \{-1, +1\}$ rozwiązuje zadanie:

$$
\min_{w,\,b,\,\xi}\ \frac{1}{2}\lVert w\rVert^2 + C\sum_{i} c_{y_i}\,\xi_i
\qquad\text{przy warunkach}\qquad y_i\big(w^\top\varphi(x_i) + b\big) \ge 1 - \xi_i,\quad \xi_i \ge 0
$$

- $\frac{1}{2}\lVert w\rVert^2$: im mniejsze, tym szerszy margines.
- $\xi_i$: o ile przykład $i$ wchodzi w margines albo leży po złej stronie granicy.
- $C$: kara za takie naruszenia. Małe $C$ daje szeroki, „łagodny” margines i prostszą granicę. Duże $C$ każe dopasować się do każdego przykładu uczącego.
- $c_k$: waga klasy (`class_weight="balanced"`), $c_k = \frac{n}{K \cdot n_k}$, gdzie $n$ to liczba przykładów, $K = 5$ to liczba klas, a $n_k$ to liczba przykładów klasy $k$. U nas waga wynosi ok. 0,41 dla Car i ok. 1,5–1,6 dla pozostałych klas, więc pomyłka na karetce kosztuje ok. 3,8 razy więcej niż pomyłka na samochodzie osobowym.

Granica nie musi być prosta, bo SVM porównuje przykłady przez jądro RBF:

$$
K(x, x') = \exp\big(-\gamma\,\lVert x - x'\rVert^2\big), \qquad \gamma = \frac{1}{\text{liczba cech}} = \frac{1}{1280}
$$

$K$ jest bliskie 1 dla wycinków o podobnych cechach i spada do 0 dla bardzo różnych. Klasa nowego wycinka zależy od ważonej sumy podobieństw do wektorów nośnych, czyli przykładów leżących przy granicy:

$$
f(x) = \operatorname{sign}\Big(\sum_i \alpha_i\, y_i\, K(x_i, x) + b\Big)
$$

Pięć klas scikit-learn obsługuje strategią „jeden na jeden”: uczy 10 klasyfikatorów, po jednym dla każdej pary klas, a wynikiem jest klasa z największą liczbą głosów.

**Co to znaczy w naszym problemie.** Wektory nośne to wycinki najtrudniejsze do rozróżnienia, np. pickupy na granicy Car–Truck albo karetki zbudowane na furgonie na granicy Ambulance–Truck. To one wyznaczają, gdzie przebiega granica między typami pojazdów.

### Cechy porównawcze: HOG

HOG (histogram zorientowanych gradientów) opisuje kształt przez kierunki krawędzi. Dla każdego piksela liczymy gradient jasności: moduł $\sqrt{g_x^2 + g_y^2}$ i kierunek $\theta = \operatorname{arctg}(g_y / g_x)$. Wycinek w skali szarości 128×128 px dzielimy na komórki 16×16 px i w każdej budujemy histogram kierunków: 12 przedziałów, każdy piksel ważony modułem gradientu. Histogramy normalizujemy w blokach 2×2 komórki (L2-Hys), co zmniejsza wpływ oświetlenia. Daje to 7 · 7 bloków · 4 komórki · 12 kierunków = 2352 cechy.

### MobileNetV2

MobileNetV2 to sieć konwolucyjna Google z 2018 r., zaprojektowana do działania na telefonach. Zamiast pełnych splotów używa splotów rozdzielnych (depthwise separable), dzięki czemu ma tylko ok. 3,5 mln parametrów. Trenowano ją na ImageNet: ok. 1,2 mln zdjęć w 1000 klasach, wśród których są m.in. *ambulance*, *school bus*, *trailer truck*, *pickup* i *moped*. Jej ostatnie warstwy reagują więc na części pojazdów, takie jak koła, szyby, kabiny, kolory i napisy. Korzystamy z nich jako z gotowych cech (transfer learning bez dotrenowywania).

### Kluczowe parametry

| Parametr | Wartość | Gdzie |
|---|---|---|
| minimalny krótszy bok ramki | 32 px | `../src/config.py` (`MIN_BOX_SIDE`) |
| wejście MobileNet | 224×224 px, RGB, normalizacja ImageNet | `../src/features.py` |
| wagi MobileNet | `IMAGENET1K_V2` z torchvision, zamrożone | `../src/features.py` |
| liczba cech | 1280 (MobileNet), 2352 (HOG) | `../src/features.py` |
| HOG | 128×128 px, 12 kierunków, komórka 16 px, blok 2×2, L2-Hys | `../src/features.py` |
| jądro SVM | RBF, `gamma="auto"` (1 / liczba cech) | `../src/train.py` |
| C | 0,3 (MobileNet), 1 (HOG) | `../src/train.py` |
| wagi klas | `class_weight="balanced"` | `../src/train.py` |
| augmentacja | odbicie lustrzane w poziomie (2× więcej danych uczących) | `../src/train.py` |
| walidacja krzyżowa | 5 foldów, `StratifiedGroupKFold`, ziarno 42 | `../src/train.py` |
| punkty odniesienia | Dummy (najczęstsza klasa); k-NN z k = 5 na pikselach 32×32 w skali szarości | `../src/train.py`, `src/features.py` |

**Dobór C** (`python -m src.tune`, walidacja krzyżowa na train + valid):

| C | accuracy | macro F1 | recall Truck (najsłabsza klasa) |
|--:|--:|--:|--:|
| 0,1 | 0,697 | 0,699 | 0,55 |
| **0,3** | **0,809** | **0,795** | **0,68** |
| 1 | 0,853 | 0,834 | 0,59 |
| 3 | 0,855 | 0,832 | 0,54 |
| 10 | 0,852 | 0,828 | 0,52 |
| 30 | 0,852 | 0,828 | 0,52 |

Od C = 0,3 w górę accuracy i macro F1 przekraczają progi z karty, więc o wyborze zdecydował recall najsłabszej klasy, czyli Truck. Najwyższy jest przy C = 0,3 (0,68). Przy C ≥ 1 accuracy i macro F1 rosną, ale recall Truck spada do 0,52–0,59, bo model częściej przypisuje wątpliwe ciężarówki do liczniejszej klasy Car: przy C = 1 trafia tam 39 ciężarówek, a przy C = 0,3 tylko 22.

## 5. Ewaluacja *(B · 8 pkt)*

**Metryka (karta, pkt 8):** accuracy ≥ 0,80, macro F1 ≥ 0,75 i recall każdej klasy ≥ 0,70.

- **accuracy**: odsetek poprawnych odpowiedzi,
- **recall** klasy $k$: $\frac{TP_k}{TP_k + FN_k}$, czyli jaką część pojazdów tej klasy model rozpoznał,
- **macro F1**: średnia z F1 pięciu klas, gdzie $F1_k = \frac{2 P_k R_k}{P_k + R_k}$, a $P_k$ to precyzja. Każda klasa waży tyle samo, więc dobry wynik na licznej klasie Car nie zasłoni słabych klas.

**Punkty odniesienia (karta, pkt 8):** Dummy, który zawsze odpowiada najczęstszą klasą (Car), oraz k-NN na surowych pikselach.

**Wyniki walidacji krzyżowej** (`python -m src.train`, 894 wycinki z train + valid, 5 foldów). Każdy wycinek oceniał model, który nie widział jego zdjęcia.

| Przypadek | Dummy | k-NN piksele | HOG + SVM | **MobileNet + SVM** | Próg z karty |
|---|--:|--:|--:|--:|--:|
| accuracy | 0,485 | 0,468 | 0,742 | **0,809** | 0,80 |
| macro F1 | 0,131 | 0,237 | 0,680 | **0,795** | 0,75 |
| recall Ambulance | 0,00 | 0,10 | 0,67 | **0,74** | 0,70 |
| recall Bus | 0,00 | 0,32 | 0,65 | **0,80** | 0,70 |
| recall Car | 1,00 | 0,84 | 0,87 | **0,82** | 0,70 |
| recall Motorcycle | 0,00 | 0,00 | 0,77 | **0,97** | 0,70 |
| recall Truck | 0,00 | 0,05 | 0,39 | **0,68** | 0,70 |
| wszystkie progi spełnione | nie | nie | nie | nie (Truck) | |

Szczegóły MobileNet + SVM:

| Klasa | precyzja | recall | F1 | liczba wycinków |
|---|--:|--:|--:|--:|
| Ambulance | 0,944 | 0,739 | 0,829 | 115 |
| Bus | 0,957 | 0,804 | 0,874 | 112 |
| Car | 0,877 | 0,818 | 0,846 | 434 |
| Motorcycle | 0,610 | 0,974 | 0,750 | 117 |
| Truck | 0,669 | 0,681 | 0,675 | 116 |

**Zbiór testowy (103 wycinki):**

> **Do uzupełnienia:** wynik wybranego modelu na zbiorze testowym. Model został wybrany na sprincie 23.11, ale w repozytorium nie ma jeszcze skryptu, który ocenia go na teście.

**Próby poprawy HOG + SVM** (`../notebooks/proba_poprawy_hog_svm.ipynb`, ta sama walidacja krzyżowa). Sprawdziliśmy oversampling, brak wag klas, dodatkową augmentację (przycięcie, jasność), histogram koloru, proporcje ramki, HOG bez rozciągania, zgrubny HOG i HOG na obrazie RGB. Żaden wariant nie przekroczył macro F1 ok. 0,70 ani recall Truck 0,42. Konsekwentnie pomagał tylko HOG na RGB (lepszy w 5 z 5 podziałów na foldy), ale średnio o +0,006 macro F1.

**Wniosek.** MobileNet + SVM wyraźnie wygrywa z punktami odniesienia. Ma macro F1 0,795 wobec 0,131 (Dummy) i 0,237 (k-NN), a jego accuracy jest wyższe o 32 i 34 punkty procentowe. Od HOG + SVM jest lepszy o 0,115 macro F1, a recall Truck wzrósł z 0,39 do 0,68. W walidacji krzyżowej spełnia progi accuracy i macro F1, ale recall Truck jest o 0,02 poniżej progu 0,70, więc nie wszystkie kryteria z karty są spełnione.

## 6. Wymagania niefunkcjonalne *(A · 5 pkt)*

**Czas działania.** Mierzone na komputerze z procesorem Apple M4 (10 rdzeni), obliczenia na CPU bez karty graficznej, PyTorch 2.14, scikit-learn 1.9.

| Krok | Czas |
|---|--:|
| `python -m src.make_crops` (1254 zdjęcia → 997 wycinków) | < 1 s |
| `python -m src.train` (4 modele w walidacji krzyżowej + model końcowy) | ok. 67 s |
| `python -m src.tune` (6 wartości C) | ok. 73 s |
| w tym: cechy MobileNet dla 1788 obrazów (wycinki + odbicia) | ok. 54 s |
| `python predict.py` dla jednego zdjęcia, razem z uruchomieniem | ok. 3 s |
| w tym: wczytanie PyTorch i modelu | ok. 2,1 s |
| każde kolejne zdjęcie w tym samym wywołaniu | ok. 0,12 s |

Pierwsze uruchomienie treningu lub predykcji pobiera wagi MobileNetV2 (ok. 14 MB) do `~/.cache/torch`, więc potrzebuje internetu. Później wszystko działa offline. Zapisany model zajmuje ok. 14 MB.

**Złe lub brakujące dane:**

- Brak zbioru (`../data/raw/data.yaml`), wycinków albo modelu kończy się komunikatem, które polecenie trzeba uruchomić najpierw, np. „Brak modelu … Najpierw uruchom: python -m src.train”.
- `../predict.py` z nieistniejącym plikiem albo z plikiem, który nie jest obrazem, wypisuje `błąd - …` dla tego pliku i przetwarza pozostałe zdjęcia.
- Zdjęcie bez pliku etykiet traktujemy jak zdjęcie bez pojazdów i pomijamy.
- Uszkodzone zdjęcia w zbiorze są pomijane i wypisywane na liście „Nieczytelne zdjęcia”.
- Błędna linia etykiety YOLO kończy się `ValueError` z treścią tej linii. Etykiety w postaci wielokąta (segmentacja) zamieniamy na ramkę otaczającą.
- Ramki mniejsze niż 32 px i zduplikowane zdjęcia są pomijane i liczone w podsumowaniu `make_crops`.
- Ścieżki z polskimi znakami działają także na Windows, bo obrazy czytamy przez `np.fromfile` + `cv2.imdecode` zamiast `cv2.imread`.
- Zdjęcie bez pojazdu i tak dostanie jedną z 5 klas, bo system nie ma odpowiedzi „nie wiem” (pkt 7).

**Powtarzalność:**

- Podział na foldy ma stałe ziarno (`RANDOM_STATE = 42`), a SVM i MobileNet w trybie `eval` działają deterministycznie. Kolejne uruchomienia na tym samym sprzęcie dają więc te same liczby. Wyniki zapisane w notatnikach 23.11 i ponowne uruchomienie 2.12 dały identyczne wartości (np. HOG + SVM: accuracy 0,742, macro F1 0,680; MobileNet + SVM przy C = 1: macro F1 0,834).
- Wersje bibliotek są przypięte w `../requirements.txt`, a wagi MobileNet mają konkretną wersję (`IMAGENET1K_V2`).
- Losowa augmentacja w notatniku z próbami poprawy ma stałe ziarno (`default_rng(0)`).

## 7. Ograniczenia *(E · 4 pkt)*

**Kiedy system się myli.** Macierz pomyłek MobileNet + SVM z walidacji krzyżowej (predykcje zwraca funkcja `train()` w `../src/train.py`):

| prawda \ predykcja | Ambulance | Bus | Car | Motorcycle | Truck |
|---|--:|--:|--:|--:|--:|
| Ambulance | **85** | 1 | 16 | 2 | 11 |
| Bus | 0 | **90** | 9 | 6 | 7 |
| Car | 2 | 0 | **355** | 56 | 21 |
| Motorcycle | 0 | 0 | 3 | **114** | 0 |
| Truck | 3 | 3 | 22 | 9 | **79** |

- **Samochody uznane za motocykle (56 z 434, czyli 13%)** to najczęstszy błąd przy C = 0,3. Przykład: wycinek `train/Car/0a03d85b3dcb2a1b_jpg__0.jpg` (112×112 px) pokazuje z bliska tylko tylną część białego auta z dłonią w kadrze, bez kół i sylwetki. Przy C = 1 ten błąd prawie znika (1 wycinek), ale wtedy 39 ciężarówek trafia do Car.
- **Ciężarówki uznane za osobówki (22 ze 116).** Klasa Truck w Open Images obejmuje też pickupy i furgony, które kształtem bardziej przypominają samochód osobowy. Przykład: `train/Truck/2c22bcb9295eacdf_jpg__2.jpg` to kilka starych furgonów z karbowanej blachy stojących w rzędzie. W jednej ramce jest kilka pojazdów, a etykieta brzmi Truck.
- **Karetki uznane za ciężarówki (11 ze 115).** Przykład: `train/Ambulance/0c5138e15c71f741_jpg__0.jpg` to brytyjska karetka z żółto-zielonym oznakowaniem i napisem AMBULANCE, widziana od tyłu i z boku. Mimo napisu i oznakowania model wybrał Truck. Kontenerowa zabudowa na podwoziu furgonu ma kształt małej ciężarówki.

**Ogólne ograniczenia:**

- Recall Truck (0,68) nie osiąga progu z karty (0,70).
- **Brak detekcji.** System klasyfikuje jeden pojazd, który wypełnia kadr. Dla całej sceny z kamery, z kilkoma pojazdami i dużą ilością tła, zwróci jedną klasę, często błędną.
- **Brak odpowiedzi „to nie pojazd”.** Zdjęcie bez pojazdu też dostanie jedną z 5 klas.
- **Mało danych i niejednoznaczne etykiety.** Poza Car mamy ok. 115 przykładów na klasę. Klasa Truck jest bardzo zróżnicowana, a pickupy są oznaczone niespójnie (`../notebooks/analiza_bledow_hog_svm.ipynb`).
- **Inna domena.** Zdjęcia pochodzą z Open Images, czyli z internetu, a nie z kamer drogowych. Na nagraniach z kamery przy polskiej drodze wynik może być inny.

**Co zrobilibyśmy dalej, mając więcej czasu:**

- dotrenowanie ostatnich warstw MobileNet (fine-tuning) zamiast samych gotowych cech; to wykracza poza klasyczne uczenie maszynowe z karty, więc wymaga zgody prowadzącego,
- doprecyzowanie klasy Truck: przeniesienie pickupów do Car, osobna klasa albo mniej klas (plan awaryjny z karty),
- więcej zdjęć ciężarówek i karetek, najlepiej z kamer drogowych,
- detektor pojazdów (np. YOLO) przed klasyfikatorem, żeby system działał na całych kadrach,
- prawdopodobieństwa z SVM (`probability=True`) i próg pewności, poniżej którego system odpowiada „nie wiem”,
- dobór wag klas albo progów decyzji, który podniesie recall Truck bez dużej straty na Car.

**Czy ta technologia jest dziś stosowana.** HOG + SVM to klasyka z lat 2000. (Dalal i Triggs, 2005, wykrywanie pieszych). Od ok. 2012 r. w rozpoznawaniu obrazów zastąpiły je sieci konwolucyjne, a dziś także transformery wizyjne i detektory w rodzaju YOLO. HOG bywa jeszcze używany na bardzo słabym sprzęcie i w dydaktyce. Podejście, które wybraliśmy na końcu, czyli gotowa, wstępnie wytrenowana sieć jako źródło cech i prosty klasyfikator na nich, nadal jest powszechne, gdy danych jest mało. MobileNet i jego następcy (MobileNetV3, EfficientNet) wciąż działają na telefonach i urządzeniach brzegowych.

## 8. Zastosowania w praktyce *(E · 4 pkt)*

- **Pomiary ruchu.** GDDKiA co 5 lat prowadzi Generalny Pomiar Ruchu, w którym pojazdy dzieli się na kategorie podobne do naszych (m.in. samochody osobowe, ciężarowe, autobusy i motocykle). Firmy takie jak Miovision sprzedają systemy, które zliczają i klasyfikują pojazdy na podstawie obrazu z kamer na skrzyżowaniach.
- **Opłaty drogowe.** Stawka zależy od kategorii pojazdu, a automatyczna klasyfikacja (czujnikami i kamerami) sprawdza, czy pojazd jest w kategorii, za którą zapłacono.
- **Zakazy wjazdu i strefy ograniczonego ruchu.** Takie zakazy egzekwuje się kamerami. Zwykle odczytują one tablice rejestracyjne i sprawdzają pojazd w bazie, a rozpoznanie typu z obrazu może być dodatkową kontrolą, np. dla ciężarówek w centrum miasta.
- **Pojazdy uprzywilejowane.** Rozpoznawanie karetek z obrazu to jeden z badanych sposobów nadawania im pierwszeństwa na skrzyżowaniach. Dziś zwykle robią to nadajniki zamontowane w pojazdach.
- **Parkingi.** Klasyfikacja pojazdów służy do naliczania opłat i do statystyk zajętości.

> **Do uzupełnienia przez zespół:** jeśli rozmawialiście z praktykiem (np. z zarządu dróg), co powiedział i co zmieniliście. Jeśli nie, usuńcie ten akapit.

## 9. Zespół *(D · 8 pkt)*

| Osoba | Za co odpowiadała |
|---|---|
| Radosław Sieroń | **Dane:** wczytywanie zbioru YOLO z pomijaniem duplikatów (`../src/dataset.py`: `BoundingBox`, `YoloDataset`, `load_crops`) i wycinanie pojazdów (`src/make_crops.py`). **Analiza:** notatniki z analizą błędów HOG + SVM i z próbami jego poprawy. **Dokumentacja:** poprawki karty tematu (5 klas, karetka, stos technologiczny), opis zbioru, duplikatów, modeli i uruchomienia w README, notatki ze sprintu 19.11. |
| Michał Zarzycki | **Model i kod:** pierwsza wersja karty tematu, struktura projektu i konfiguracja (`../src/config.py`), cechy HOG, pikselowe i MobileNet (`src/features.py`), trening z punktami odniesienia, walidacją krzyżową i wyborem modelu (`src/train.py`), dobór C (`src/tune.py`), przyspieszenie treningu przez jednorazowe liczenie cech, klasyfikator i skrypt predykcji (`src/classifier.py`, `predict.py`), notatki ze sprintów 5.11 i 23.11. |
| Wspólnie | Decyzje ze sprintów: plan awaryjny MobileNet + SVM i wybór ostatecznego modelu (sprint 23.11). |

**Zmiany ról.** W karcie tematu (21.10) Radosław Sieroń miał odpowiadać za poszukiwanie danych, dokumentację i prezentację, a Michał Zarzycki za implementację kodu i prezentację. Od sprintu 5.11 kod pisały obie osoby. Po stronie Radosława był kod związany z danymi (wczytywanie zbioru i wycinanie pojazdów), co łączyło się z jego wstępną rolą przy danych, a potem także notatniki z analizą. Po stronie Michała były cechy, trening i model. Wkład zgadza się z historią repozytorium: każda osoba ma po 8 commitów (autorzy `rsieron-create` i `m-zarzycki`).

## 10. Uruchomienie *(C · 4 pkt)*

**Wymagania:** Python 3.13, kilkaset MB miejsca na biblioteki (PyTorch) i internet przy pierwszym uruchomieniu (pobranie wag MobileNetV2). Karta graficzna nie jest potrzebna.

**1. Pobranie repozytorium**

```bash
git clone https://github.com/m-zarzycki/Vehicle-Type-Detector.git
cd Vehicle-Type-Detector
```

**2. Środowisko i biblioteki**

macOS / Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**3. Dane**

Na stronie [Vehicles-OpenImages, wersja 1](https://universe.roboflow.com/roboflow-gw7yv/vehicles-openimages/dataset/1) wybierz *Download Dataset*, format **YOLOv8** i pobranie pliku ZIP. Roboflow może poprosić o założenie darmowego konta. Rozpakuj plik do `../data/raw`:

```bash
mkdir -p data/raw
unzip ~/Downloads/<pobrany-plik>.zip -d data/raw
```

W `../data/raw` muszą się znaleźć bezpośrednio `data.yaml` oraz foldery `train/`, `valid/` i `test/`. Jeśli są w podfolderze, przenieś je poziom wyżej.

**4. Uruchomienie** (z katalogu projektu, przy aktywnym `.venv`):

```bash
python -m src.make_crops     # wycinki pojazdów → data/crops/
python -m src.train          # walidacja krzyżowa i wybór modelu → models/vehicle_classifier.joblib
python predict.py data/crops/test/Bus/00e481ea1a520175_jpg__0.jpg
```

**Gdzie pojawia się wynik:**

- `make_crops` wypisuje tabelę wycinków na klasę i zapisuje je w `data/crops/<split>/<klasa>/`,
- `train` wypisuje tabelę z walidacji krzyżowej (jak w pkt 5) i raport dla najlepszego modelu, a model zapisuje w `../models/vehicle_classifier.joblib`,
- `../predict.py` wypisuje dla każdego zdjęcia ścieżkę i klasę, np. `data/crops/test/Bus/00e481ea1a520175_jpg__0.jpg: Bus`.

Opcjonalnie `python -m src.tune` pokazuje dobór parametru C, a notatniki z `../notebooks` można otworzyć przez `jupyter lab`.

**Częste problemy:**

- `No module named 'src'`: skrypty z `../src` uruchamiamy jako moduły z katalogu projektu (`python -m src.train`), a nie jako `python src/train.py`.
- `command not found: python` (macOS): środowisko nie jest aktywne. Uruchom `source .venv/bin/activate`.
- `CERTIFICATE_VERIFY_FAILED` przy pobieraniu wag (macOS, Python z python.org): uruchom raz `/Applications/Python 3.13/Install Certificates.command`.

## 11. Narzędzia AI

Korzystaliśmy z Claude (Claude Code w aplikacji Claude na komputer) przy:

- debugowaniu uruchamiania: brak polecenia `python` na macOS i nieaktywne środowisko, błąd `No module named 'src'`, błąd certyfikatu SSL przy pobieraniu wag MobileNet,
- wyjaśnianiu kodu (rola klas i funkcji) i idei cech z MobileNet,
- przygotowaniu wersji roboczej tej dokumentacji. Liczby pochodzą z ponownego uruchomienia skryptów z repozytorium (`src.make_crops`, `src.train`, `src.tune`, `../predict.py`).

> **Do uzupełnienia przez zespół:** czy i do czego jeszcze korzystaliście z narzędzi AI, np. przy pisaniu kodu lub notatników.
