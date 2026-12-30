# Windows: instrukcja dla Claude

Dla Claude Code na komputerze z Windows 10 lub 11 (x64). Cel: działająca aplikacja 3D Scan Corrector.
Odpowiadaj użytkownikowi po polsku.

**Użytkownik może wkleić Claude'owi to polecenie:**

> Sklonuj repozytorium `matithemati/3d-scan-corrector` do folderu `C:\dev\scan-corrector` i uruchom aplikację
> według pliku `docs/windows.md`. Zacznij od części A. Część B zrób tylko wtedy, gdy A się nie uda albo o to poproszę.

## Zanim zaczniesz

Sprawdź w PowerShell i powiedz użytkownikowi, jeśli czegoś brakuje:

```powershell
$env:PROCESSOR_ARCHITECTURE   # ma być AMD64; Windows na ARM nie jest obsługiwany
```
```powershell
"{0:N0} GB pamięci" -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)   # zalecane 16 lub więcej
```
```powershell
"{0:N0} GB wolne" -f ((Get-PSDrive C).Free / 1GB)   # część A: 5 GB, część B: 15 GB
```

Zasady:
- Zanim zainstalujesz program, powiedz, co to jest, i poczekaj na zgodę.
- Repozytorium jest prywatne. Użytkownik loguje się do GitHuba sam (`gh auth login` otwiera przeglądarkę). Nie proś
  o hasło ani o token.
- Nie proś o klucz API Anthropic. Użytkownik wpisuje go sam w Ustawieniach aplikacji.
- Skany i zdjęcia są prywatne. Nie dodawaj ich do gita.

## A. Gotowy instalator (zalecane)

1. Potrzebne są `git` i `gh`. Jeśli ich nie ma:
   ```powershell
   winget install --id Git.Git -e
   ```
   ```powershell
   winget install --id GitHub.cli -e
   ```
   Potem otwórz nowe okno PowerShell, żeby polecenia były widoczne.
2. Poproś użytkownika, żeby się zalogował:
   ```powershell
   gh auth login
   ```
3. Pobierz repozytorium i instalator:
   ```powershell
   gh repo clone matithemati/3d-scan-corrector C:\dev\scan-corrector
   ```
   ```powershell
   gh release download --repo matithemati/3d-scan-corrector --pattern "*.exe" --dir "$env:USERPROFILE\Downloads" --clobber
   ```
   Jeśli nie ma wydania z plikiem `.exe`, zajrzyj do `gh run list --repo matithemati/3d-scan-corrector --workflow installer.yml`. Gdy budowanie
   trwa, poczekaj. Gdy się nie udało, przejdź do części B.
4. Uruchom instalator:
   ```powershell
   Start-Process (Get-ChildItem "$env:USERPROFILE\Downloads\3D-Scan-Corrector-*-win-x64.exe" | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
   ```
   Instalator nie ma płatnego podpisu, więc Windows może pokazać okno SmartScreen. Decyzję podejmuje użytkownik:
   „Więcej informacji”, potem „Uruchom mimo to”. Kopiowanie plików może potrwać kilka minut. Nie wyłączaj SmartScreen ani programu antywirusowego.
5. Użytkownik otwiera **3D Scan Corrector** z menu Start. Aplikacja działa, gdy w prawym górnym rogu widać
   „Silnik 3D gotowy”. Pierwszy start może trwać do minuty.
6. Pokaż użytkownikowi instrukcję obsługi:
   ```powershell
   Start-Process C:\dev\scan-corrector\docs\Instrukcja-obslugi.pdf
   ```

## B. Uruchomienie z kodu

Do zmieniania aplikacji albo gdy instalator nie działa. Folder powinien mieć krótką ścieżkę bez polskich znaków,
np. `C:\dev\scan-corrector`, i nie może leżeć w OneDrive.

1. Potrzebne są też Node 22 lub nowszy i uv. Python pobierze się sam.
   ```powershell
   winget install --id OpenJS.NodeJS.LTS -e
   ```
   ```powershell
   winget install --id astral-sh.uv -e
   ```
   Otwórz nowe okno PowerShell i sprawdź `node --version` oraz `uv --version`.
2. W folderze repozytorium, po kolei (razem kilka GB do pobrania):
   ```powershell
   cd C:\dev\scan-corrector
   ```
   ```powershell
   uv run --no-project scripts/fetch_models.py
   ```
   ```powershell
   uv sync --project engine --locked
   ```
   ```powershell
   npm.cmd ci
   ```
   Pisz `npm.cmd` i `npx.cmd`, bo PowerShell często blokuje same `npm` i `npx`. Nie zmieniaj z tego powodu zasad
   wykonywania skryptów.
3. Sprawdź silnik. Każda linia powinna zaczynać się od `ok`:
   ```powershell
   uv run --project engine scan-engine selftest
   ```
4. Uruchom aplikację. Okno działa, dopóki działa to polecenie, więc uruchom je w tle:
   ```powershell
   npm.cmd run dev
   ```

### Własny instalator

```powershell
uv run --no-project scripts/build_runtime.py
```
```powershell
cd apps\desktop; npx.cmd electron-vite build; npx.cmd electron-builder --win --publish never
```

Wynik: `apps\desktop\release\3D-Scan-Corrector-<wersja>-win-x64.exe`. Jeśli electron-builder zgłosi brak prawa do
tworzenia dowiązań symbolicznych, użytkownik może włączyć Tryb dewelopera w ustawieniach Windows i powtórzyć polecenie.

## Gdy coś nie działa

| Objaw | Co sprawdzić |
|---|---|
| „Silnik 3D się nie uruchomił” | Dziennik: `Get-Content "$env:APPDATA\3D Scan Corrector\logs\engine.log" -Tail 50` |
| `DLL load failed` w części B | Brakuje bibliotek Microsoft C++: `winget install --id Microsoft.VCRedist.2015+.x64 -e` |
| Aplikacja znika przy dużym skanie | Pamięć: jeden skan potrafi zająć 8 GB. Zamknij inne programy. |
| Program antywirusowy przenosi pliki do kwarantanny | Pokaż użytkownikowi, które to pliki. Decyzję o wyjątku podejmuje użytkownik. |
| Zbyt długa ścieżka | Przenieś repozytorium bliżej głównego folderu dysku |

Żeby sprawdzić zainstalowaną wersję bez okna (wszystkie linie mają mieć `ok`), wstaw folder, w którym jest aplikacja:

```powershell
$app = "$env:LOCALAPPDATA\Programs\3D Scan Corrector\resources"
$env:SCAN_ENGINE_MODELS = "$app\engine\models"; & "$app\runtime\python.exe" -I -B -m scan_engine selftest
```

Jeśli poprawisz błąd w kodzie, uruchom testy z `CLAUDE.md` i zapytaj użytkownika, zanim zrobisz commit lub push.
