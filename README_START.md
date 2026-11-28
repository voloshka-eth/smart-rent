# SmartRent AI — kompletny pakiet Etap 1 (Rozpoznawanie wzorców)

**Autorzy:** Ivan Kokhman (104432), Błażej Krasucki (103885) · Politechnika Opolska · 2026/2027

## Do przekazania prowadzącemu

- `slides/SmartRent_Etap1_Prezentacja_PL.pptx` — 20 edytowalnych slajdów + notatki prelegenta. Podstawowa prezentacja: 10–15 minut, krócej omawiaj szczegółowe wykresy.
- `slides/SmartRent_Etap1_Prezentacja_PL.pdf` — wersja do otwarcia bez PowerPoint.
- `docs/Protokol_badania_Etap1.pdf` oraz `.docx` — wymagany **protokół ok. 1 strony**.
- `docs/Informacja_AI_wzor_roboczy.pdf` oraz `.docx` — **projekt** informacji o AI. **Trzeba przenieść do właściwego Załącznika 2A**, którego oficjalnego szablonu nie otrzymano.

## Do przygotowania do pytań

- `docs/Szpargalka_matematyka_UA_PL.pdf` / `.docx` — proste objaśnienia, wzory, przykłady obliczeniowe, krótkie odpowiedzi po polsku.
- `docs/Notatki_do_wystapienia_PL.pdf` / `.docx` — treść do wypowiedzenia na kolejnych slajdach.
- `code/demo_ordered_ts.py` — miniaturowe odtworzenie **idei ordered TS** z publikacji (nie reimplementacja całego CatBoost).

## Na czym opieramy badanie?

**Publikacja:** L. Prokhorenkova i in., *CatBoost: unbiased boosting with categorical features*, NeurIPS 2018; https://arxiv.org/pdf/1706.09516 — sekcja **3.2**, strony **3–4 PDF**, równania **(4)–(5)**. Ręczny przykład z czterema ofertami jest adaptacją wzorów, a nie replikacją wyników liczbowych autorów.

**Kontekst walidacji:** Roberts et al., *Cross-validation strategies...*, *Ecography* 2017; https://doi.org/10.1111/ecog.02881.

**Dane:** 9 752 ogłoszenia, 9 miast, 49 cech dla modelu Full (Basic 21 + Regex 21 + OSM 7). Źródło: Otodom.pl pobierany za pomocą https://github.com/matercomus/otodom-cli. Zbiór zawiera ceny **ofertowe**, a nie potwierdzone stawki z umów.

**Wyniki:** wszystkie liczby na slajdach pochodzą z plików `source_results/` i odpowiadają eksperymentowi na tym samym zbiorze `rentals_v3.csv` z tym samym schematem random/spatial 5-fold. Wyniki pełnego protokołu: CatBoost Full Spatial MAE 579,03 PLN; ensemble 50/50 — 567,39 PLN. Są to **wyniki eksploracyjne**, wymagają testu przyszłościowego.

## Jak powtórzyć testy?

```powershell
python -m pip install -r requirements.txt
python code/demo_ordered_ts.py
python code/reproduce_comparison.py --input rentals_v3.csv --out results --validation spatial --folds 5
python code/reproduce_comparison.py --input rentals_v3.csv --out results --validation random --folds 5
python code/benchmark_other_models.py
```

Uwaga: `code/benchmark_other_models.py` zapisuje wyniki do folderu `code/benchmarks/`. Może wymagać kilku minut, zależnie od komputera. Dla reprodukcji należy zachować wersje środowiska, `seed=42`, ten sam plik wejściowy i nie dobierać parametrów na wynikach foldów testowych.

## Kontrola Etap 1

| Wymaganie | Dowód |
|---|---|
| Problem, temat, cel, pytania, hipotezy | Slajdy 2–3, protokół |
| Publikacja i dokładny fragment | Slajdy 4–5, 9–10; artykuł §3.2, eq. (4)–(5) |
| Matematyka, 1–2 wzory, definicje symboli | Slajdy 8–10 i 13; osobna ściąga |
| Przykład obliczeniowy | Slajd 10; `code/demo_ordered_ts.py` |
| Dane, modele, metryki, walidacja | Slajdy 6–7, 11–16 |
| Parametry, powtórzenia i ochrona przed leakage | Slajdy 11–13; protokół |
| Próba uruchomienia i plan na zwykłym komputerze | Slajdy 18–19; kod i raporty OOF |
| Odróżnienie odtworzenia od adaptacji | Slajd 5 i protokół |
| Drugi zbiór do replikacji | Slajd 19: UCI Apartment for Rent Classified (USA), plan, jeszcze nie wykonano |
| Protokół 1 str. | `docs/Protokol_badania_Etap1.pdf` |
| Informacja o AI wg załącznika | **Projekt treści jest; przed złożeniem konieczny oficjalny Załącznik 2A** |

## Co nie jest jeszcze zakończone?

1. Do obowiązkowego złożenia należy uzyskać właściwy druk **Załącznika 2A** i dopasować deklarację AI do rzeczywistego udziału autorów.
2. Warto zebrać dodatkowe świeże ogłoszenia i wykonać niezależny test czasowy; nie przedstawiać Random/Spatial CV jako zewnętrznej walidacji produktu.
3. Alternatywny zbiór UCI: https://archive.ics.uci.edu/dataset/555/apartment. **Replikacja na nim jest planowana, jeszcze nie wykonana.**
4. Upewnić się przed publikacją surowych danych, że wolno je udostępniać zgodnie z prawami serwisu Otodom.

Repozytorium: https://github.com/voloshka-eth/smart-rent
