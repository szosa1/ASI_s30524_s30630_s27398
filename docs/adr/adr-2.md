# ADR-2: Wybór modelu produkcyjnego i jego postać jako artefaktu

- **Status:** Przyjęty
- **Sprint:** S3
- **Autor:** Igor Kordaczuk @PyszneMaselko
- **Recenzent:** Jakub Jaworski @jamejj

## Kontekst

Musimy wybrać jeden model, który w Sprincie 4 trafi do API i będzie przewidywał dla pojedynczych
sesji, czy zakończą się zakupem (Revenue = true, 15,5% sesji). Główna metryka
projektu to F1 dla klasy pozytywnej. DummyClassifier ma F1 = 0,0.

Wszystkie modele trenowaliśmy na tym samym splicie z kontraktu (stratified_random, 9 864 rekordy
treningowe, 2 466 testowych) i na tych samych 16 ALLOWED FEATURES. Oprócz F1 liczy się to, co ważne w serwowaniu: czas predykcji jednego rekordu,
rozmiar artefaktu i pamięć po wczytaniu modelu.

## Rozważone opcje

1. **`baseline_logreg`:** sklearn Pipeline (imputacja, skalowanie, one-hot + LogisticRegression)
   ze Sprintu 2.
2. **`ag_medium`:** AutoGluon TabularPredictor, preset `medium_quality`, limit 120 s.
3. **`ag_good`:** AutoGluon TabularPredictor, preset `good_quality`, limit 300 s.

Wyniki (zbiór testowy, pełne dane):

| Model | F1 | Precision | Recall | Predykcja 1 wiersza [ms] | Pamięć po wczytaniu [MB] | Rozmiar artefaktu [MB] |
|---|---|---|---|---|---|---|
| `baseline_logreg` | 0,385 | 0,259 | 0,749 | 3,5 | 144 | 0,009 |
| `ag_medium` | 0,377 | 0,275 | 0,599 | 162,3 | 223 | 283 |
| `ag_good` | 0,388 | 0,295 | 0,568 | 19,2 | 175 | 390 |

Pomiar: node `compare_models` (`kedro run`). Czas to średnia ze 100 predykcji jednego wiersza
po rozgrzaniu. Pamięć to RSS osobnego procesu po wczytaniu modelu. Rozmiar to katalog modelu
na dysku. Metryki jakości pochodzą z runów W&B.

## Decyzja

Model produkcyjny to **`baseline_logreg`** (production_model: baseline_logreg w
conf/base/parameters.yml).

`ag_good` ma najwyższe F1, ale przewaga to tylko 0,003. Za tę różnicę płacilibyśmy artefaktem
ponad 40 000 razy większym (390 MB zamiast 9 KB), 5 razy wolniejszą predykcją (19,2 ms zamiast
3,5 ms) i ciężką zależnością autogluon w obrazie API. Baseline ma też wyraźnie wyższy recall
(0,749 vs 0,568): znajduje 286 z 382 zakupów w zbiorze testowym, a ag_good tylko 217.

| Wielkość | Wartość | Skąd pochodzi |
|---|---|---|
| F1 `baseline_logreg` / `ag_good` / `ag_medium` | 0,385 / 0,388 / 0,377 | W&B, runy `0tl5tska`, `l34uff0k`, `zyrghh4f` |
| Rozmiar artefaktu `baseline_logreg` / `ag_good` | 0,009 MB / 390 MB | `data/08_reporting/model_comparison.csv` |
| Predykcja 1 wiersza `baseline_logreg` / `ag_good` | 3,5 ms / 19,2 ms | `data/08_reporting/model_comparison.csv` |
| Pamięć po wczytaniu `baseline_logreg` / `ag_good` | 144 MB / 175 MB | `data/08_reporting/model_comparison.csv` |

**Postać artefaktu:** pakiet modelu, czyli katalog model/ + metadata.json (cechy, target,
klasa pozytywna, próg 0,5, metryki, Git SHA, fingerprint danych, wersje bibliotek), zapisywany i
wczytywany wspólnymi funkcjami save_model_package / load_model_package. Pakiet jest w W&B jako
Artifact `online-shoppers-model` z aliasem production. Kolejne sprinty pobierają model po
aliasie, a nie po numerze runu. scripts/smoke_production.py sprawdza, że pobrany model się
wczytuje i przewiduje.

## Odrzucone alternatywy

- **`ag_good`:** najlepsze F1, ale różnica 0,003 jest w granicach szumu (to zaledwie kilka
  trafień na 382 pozytywnych przykładach). Nie uzasadnia 390 MB artefaktu, wolniejszej predykcji
  i zależności od AutoGluona w API.
- **`ag_medium`:** gorsze F1 od baseline'u (0,377), najwolniejsza predykcja (162 ms) i 283 MB
  artefaktu. Przegrywa w każdym kryterium.

## Konsekwencje

- Ułatwia: mały obraz Dockera i szybki start API w Sprincie 4. API nie potrzebuje `autogluon`,
  wystarczy scikit-learn z wersją zapisaną w `metadata.json`.
- Utrudnia: niska precision (0,259). Około 3 na 4 sesje oznaczone jako „zakup” to fałszywe
  alarmy, co trzeba opisać użytkownikom API (Model Card).

## Historia

| Data | Zmiana |
|---|---|
| 2026-12-01 | utworzenie |
