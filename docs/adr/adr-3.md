# ADR-3: Jak model trafia do usługi i obrazu

- **Status:** propozycja
- **Sprint:** S4
- **Autor:** Igor Kordaczuk @PyszneMaselko
- **Recenzent:** Szymon Olszewski @szosa1

## Kontekst

API ma serwować model `production` ze Sprintu 3 (`baseline_logreg`, W&B Artifact
`online-shoppers-model:production`, pakiet `model/` + `metadata.json`). Usługa działa w kontenerze
lokalnie (S4), a w następnych sprintach w Docker Compose i w Cloud Run. Model ma być wczytany raz przy starcie,
z bibliotekami w wersjach z `metadata.json`, a obraz nie może zawierać sekretów.

## Rozważone opcje

1. **Model w obrazie:** przed buildem pobieramy `production` z W&B do `models/production/`,
   a Dockerfile kopiuje go do `/app/model`.
2. **Pobieranie z W&B przy starcie kontenera.**
3. **Model z zewnętrznego magazynu** podpinanego w runtime.

## Decyzja

Wybieramy opcję 1. Jeden obraz to jedna wersja kodu i jedna wersja modelu: `/healthz` zawsze
pokazuje, co działa, a powrót do poprzedniej wersji to uruchomienie poprzedniego obrazu.
Kontener nie potrzebuje klucza W&B ani internetu przy starcie.

Obraz zawiera tylko zależności serwowania (`requirements/api-runtime.txt`), z bibliotekami modelu
w wersjach z `metadata.json`, bez Kedro, W&B i AutoGluona. Baza SQLite leży na wolumenie `/data`.

| Wielkość | Wartość | Skąd pochodzi |
|---|---|---|
| Rozmiar pakietu modelu | 12 KB | `models/production/` |
| Wersja modelu w usłudze | `baseline_logreg@6a5b459` | `/healthz` |
| Rozmiar obrazu (na dysku / skompresowany) | 728 MB / 164 MB | `docker image ls asi-api:s4` |
| Pamięć kontenera po predykcji | 131,8 MiB | `docker stats` (taka sama przy limicie 512 MB i 256 MB) |
| Najniższy sprawdzony limit pamięci, przy którym smoke przechodzi | 256 MB (51% wykorzystania) | `docker run --memory=256m` + `scripts/smoke_api.py` |

## Odrzucone alternatywy

- **Pobieranie z W&B przy starcie:** w kontenerze byłby dodatkowy sekret - klucz W&B, start
  zależałby od sieci, a ten sam obraz mógłby serwować różne modele po zmianie aliasu.
- **Zewnętrzny magazyn modelu:** dodatkowa infrastruktura niepotrzebna przy modelu 12 KB.
  Wrócimy do, jeśli model urośnie.

## Konsekwencje

- Zmiana modelu oznacza pobranie nowego `production` i przebudowę obrazu.
- Przed `docker build` trzeba pobrać artefakt do `models/production/` - folder poza gitem.
- S5: ten sam obraz w Docker Compose z Postgresem (inny `DATABASE_URL`).
- S6: obraz `linux/amd64` w Artifact Registry, `API_KEY` z Secret Managera; pamięć Cloud Run
  z zapasem ponad zmierzone 132 MiB.

## Historia

| Data | Zmiana |
|---|---|
| 2026-12-17 | szkic: jak model trafia do usługi i obrazu |
