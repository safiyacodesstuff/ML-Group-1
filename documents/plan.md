# PLAN: Book Recommender System (ML Gruppe 1, HWS 2026/27)

Stand: 28.11.2026 (Version 3: Phase 0 durchgelaufen; Entscheidungen D7, D14, D16, D17 angepasst, Zahlen aktualisiert). **Diese eine Datei ersetzt `ws1-regression-classification.md` und `ws2-clustering-jaccard.md`** (beide nach `documents/archive/` verschieben, nicht löschen).
Abgabe: Di 08.12.2026, 23:59 (Notebook + Daten als ZIP, Slides als PDF/PPTX). Präsentation: Do 10.12.2026, 10 Min + 5 Min Q&A.

---

## 0. Hinweise für Claude Code (zuerst lesen)

- Diese Datei ist die Wahrheit für das **Vorgehen**. `ml-toolkit.md` und `ml-toolkit-python.md` sind die Wahrheit für **erlaubte Methoden** und dürfen **nicht verändert** werden.
- Nur Methoden aus dem Toolkit (plus pandas/numpy-Standard). **Keine Textverarbeitung** (keine Term-Vektoren, kein Sentiment, kein NLP). Einzige bewusste Abweichung: Jaccard wird **sparse** berechnet (gleiche Formel wie im Kurs, siehe M1).
- Notebook (Code, Kommentare, Markdown-Zellen) und Slides: **Englisch**. Diese Datei: Deutsch.
- Überall `SEED = 42`.
- Neue Erkenntnisse (Zahlen, Entscheidungen, offene Fragen) in **Abschnitt 13 (Logbuch)** eintragen, nicht in neue Dateien.
- **KI-Nutzung:** für das Projekt erlaubt (Gruppe, Stand 28.11.). Jede Person muss **jede Zeile** ihres Codes in der Präsentation erklären können. Deshalb: einfacher, lesbarer Code, nur Toolkit-Methoden, vektorisiertes pandas statt Schleifen über Zeilen. Notebooks immer mit „Restart and Run All" prüfen (Zellen wie `df = df[...]` sind nicht wiederholbar).

---

## 1. Ziel und Geschichte

Eine Frage, mehrere Wege: **„Welche Bücher empfehlen wir einem User?"**

| Weg | Idee | Modul |
|---|---|---|
| Verhalten | Bücher, die von denselben Leuten gemocht werden (Jaccard) | M1 |
| Vorhersage | Wird dieser User dieses Buch mögen? (Klassifikation) | M2 |
| Eigenschaften | Bücher mit ähnlichen Merkmalen (K-Means) | M3 |
| Leser-Gruppen | User mit ähnlichem Lesegeschmack gruppieren (K-Means auf User-Tabelle), Ergänzung zu M3 | M3b |
| Datenbereinigung | Auffällige User analysieren (DBSCAN) und Burst-User ausschließen | M4 (Teil von Phase 0) |

Alle Wege werden mit **demselben Test** verglichen (Abschnitt 5). Yanniks Vorgabe: „It's not about performance". Der Prozess zählt, nicht die Zahl.

**Fokus für die 10 Minuten (D15):** Hauptgeschichte = M1 + M2 + die P1-Vergleichstabelle mit Baselines. M3, M3b und M4 bekommen je höchstens eine Folie (Abschnitt 12).

Bewusst **nicht** gemacht (und in der Diskussion begründbar): Score-Regression (fast identisch mit Klassifikation), Review-Features (`review_length`, `helpfulness_ratio`, `summary_length`: existieren vor dem Review nicht), `Price` (84 % fehlen), jede Textverarbeitung (nicht im Kurs).

---

## 2. Entscheidungen

| ID | Entscheidung | Default | Status |
|---|---|---|---|
| D1 | „Like" = `review/score >= 4` | ja | fix |
| D2 | Buch = `Title` (Ausgaben mit anderer `Id` werden zusammengelegt) | ja | fix |
| D3 | Dubletten: je (`User_id`,`Title`) das **früheste** Review behalten (vorher nach `review_date`, dann `Id` sortieren, sonst nicht reproduzierbar) | ja | fix |
| D4 | Split: einmal, zufällig, stratified nach Like, 80/20, vor allen Features | ja | fix |
| D5 | Score-basierte Features **nur aus dem Train-Teil** (Train out-of-fold, 5 Folds) | ja | fix |
| D6 | Power-User-Grenze `CAP` für Reviews pro User. User mit mehr als `CAP` Reviews werden **ganz** aus dem Modellsatz ausgeschlossen (nicht gekürzt) | 100 | Parameter, in M1 verglichen (50/100/200/None) |
| D7 | Auffällige User ausschließen: nur **Burst-User** (≥ 20 Reviews an einem Tag **und** Score-Streuung < 0,5). DBSCAN-Noise wird analysiert und als Flag gespeichert, aber **nicht** ausgeschlossen (Anzahl hängt stark an `eps`; Gruppe gemischt; Schwärme findet DBSCAN nicht) | Burst ja, DBSCAN nein | **fix (28.11.)**; M1 vergleicht mit/ohne |
| D8 | Kategorien: Top 20 + `Other` + `Unknown` (22 Gruppen) | ja | Top-N optional 10/20/30 |
| D9 | Jaccard-Matrix: 1 nur bei Score ≥ 4 | ja | offen |
| D10 | Grid-Search-Metrik für M2 | `roc_auc` | offen (alternativ `f1_macro`) |
| D11 | Eval-Protokoll: 1 verstecktes Buch + 99 Negative | ja | siehe Abschnitt 5, P2 optional |
| D12 | Globaler Zeit-Split | **verworfen** | nur Diskussionspunkt (Test-User haben zu wenig Historie: nur 6.363 Test-User mit ≥ 5 Train-Reviews) |
| D13 | Gleichstand im Ranking: erst Popularität (gemochte Train-Reviews), dann zufällig mit `SEED`; Kandidatenreihenfolge vor dem Sortieren mischen; `hidden_title` nie an fester Position | ja, alle Module | fix (sonst stilles Leck, HR künstlich hoch) |
| D14 | Tuning von M1 (Cap, Aggregation, Ausschluss) und ggf. M3/M3b nur auf **2.000 eigenen Validierungs-Usern**, getrennt von den 5.000 Test-Usern. Auch Validierungs-User verstecken ein gemochtes **Test**-Review (andere User, kein Sonderfall für die Module) | ja | fix (geändert 28.11.) |
| D15 | Präsentationsfokus: M1 + M2 + P1-Tabelle ausführlich, M3/M3b/M4 je eine Folie | ja | fix |
| D16 | Spalte `in_model_set` in `reviews_filtered.parquet` (Cap 100 und nicht auffällig). M2/M3/M3b nutzen sie, M1 wendet seinen Cap selbst an. Zusätzlich `is_dbscan_noise` und `is_burst` für das M1-Experiment | ja | fix (28.11.) |
| D17 | Abgabe **Variante A**: `reviews_clean.parquet` + `books_meta.parquet` im ZIP (80,5 MB + 7,2 MB; kein offizielles Größenlimit bekannt), das Abgabe-Notebook führt 0b–0d live aus. Bei einem Upload-Limit: nur User mit ≥ 5 Reviews abgeben (identische Ergebnisse) | ja | fix (28.11.), bei Yannik/Moodle nach Limit fragen |

---

## 3. Daten-Fakten (Zeilen „roh": Analyse 27.11.; übrige Zeilen: Phase 0 vom 28.11.; Material für „Nature of the Data")

Roh: 2 Dateien (`Books_rating.csv` 2,7 GB, `books_data.csv` 173 MB), Join über `Title`.

| Thema | Wert |
|---|---|
| Reviews / Bücher / User | 3.000.000 / 212.403 / 1.008.972 |
| Join-Verlust | 208 Reviews |
| Reviews ohne `User_id` | 561.787 (18,7 %) |
| Score-Verteilung | 1: 202k, 2: 151k, 3: 254k, 4: 586k, 5: 1.807k → Anteil ≥ 4: **79,8 %** |
| Zeitraum | Kern 1998–2012, Peak 2012, Ausreißer 1969 (→ vor 1996 verwerfen); `review/time` nur tagesgenau |
| Dubletten (User,Buch) | 807.183; meist dieselbe Bewertung mit anderer `Id` (nur 4,6 % komplett identisch, 2.482 Paare mit anderem Score) |
| Zeilen nach Cleaning | 3.000.000 → 2.999.792 (Join, Zeilen ohne Titel entfernt) → 2.438.018 (ohne Score/User) → 2.437.999 (vor 1996 entfernt) → **2.115.793** (Dedupe entfernt 322.206) |
| Aktivität User | roh: Median 1, Mittel 2,4; ≥ 5 Reviews: 83k User; ≥ 10: 30k. Nach Dedupe: 1.008.954 User, davon **20.104** mit ≥ 10 Reviews |
| Aktivität Bücher (roh) | Median 2, Mittel 11,8; ≥ 10: 37k; ≥ 50: 7k; ≥ 100: 3,2k; Max 18.237 |
| Gefilterter Satz (User ≥ 5 & Buch ≥ 10, 8 Runden) | **537.831 Reviews, 44.609 User, 10.698 Bücher** (25 % der Reviews, 4,4 % der User, 5 % der Bücher); Like 80,5 %. Runde 1: 601.995 Reviews, Runden 2–7 entfernen weitere ca. 64.000 |
| Split (80/20, stratifiziert) | Train 430.264, Test 107.567 Reviews; Like-Anteil je 80,5 %; 80,7 % der User haben Reviews in Train und Test |
| Modellsatz (Cap 100, ohne Burst-User) | **461.604 Reviews, 44.047 User, 10.698 Bücher** (86 % des gefilterten Satzes); 1.905 Bücher haben darin < 10 Reviews |
| Über Cap (> 100 Reviews) im gefilterten Satz | 71.017 Reviews (13,2 %); davon 68.407 nicht auffällig, 2.610 auffällig. Anteil an den Buchpaaren (alt: 82,3 %, 519 User) neu berechnen |
| Fehlend (Buch-Metadaten) | `Price` 84 %, `ratingsCount` 45 %, `publisher` 35,7 %, `categories` 19,4 %, `authors` 14,8 %, `publishedDate` 11,9 % |
| Kategorien | 10.883 verschieden; 171.205 Bücher mit Kategorie (80,6 %), 41.199 Unknown; alle Listen haben Länge 1; Top 10/20/30/50 decken 59,6/70,7/77,4/84,4 % der Reviews (roh); 93,6 % der Kategorien haben < 10 Bücher (zusammen 6,5 % der Reviews). Nach Dedupe: Fiction 25,3 %, Other 24,1 %, Unknown 17,9 %, Juvenile Fiction 5,5 %, Biography & Autobiography 3,8 % der Reviews (22 Gruppen) |
| User × Gruppe (Top20 + Other, Modellsatz, vor Out-of-fold) | ≥ 1 weitere Review in derselben Gruppe: 89,3 %; ≥ 3: 68,6 % |
| Auffällige User (≥ 10 Reviews: 20.104 User) | 2.948 mit konstantem Score (Streuung 0). DBSCAN (eps 0,3): 1.311 Noise (6,5 %); Burst-Regel (≥ 20 Reviews/Tag und Streuung < 0,5): 187 User (Grenze 10: 2.466, Grenze 50: 16). Markierte Reviews im gefilterten Satz: 7.820 (1,5 %). Roh: bis 5.795 Reviews/User, bis 561 Reviews/Tag |
| Helpfulness | 29,4 % ohne Stimmen (0/0), Median-Ratio 0,85; 7 Zeilen mit mehr Ja- als Gesamtstimmen (Spalten werden nicht als Feature genutzt) |
| Baselines (Klassifikation) | Mehrheitsklasse 79,8 % Accuracy; Buch-Durchschnitt-Regel 76,7 % |
| `publishedDate` | Ausreißer (Jahre 1016, 2030); gültig 1500–2026: 88,2 %, Median 2005 |
| Evaluation (0d) | 30.543 berechtigte User; 5.000 Test- und 2.000 Validierungs-User; 700.000 Kandidatenzeilen; 0 % der versteckten Bücher ohne gemochtes Train-Review |

Roh-Zahlen (vor Dedupe) stammen aus der Analyse vom 27.11. und werden nur für „Nature of the Data" verwendet. Alle Modellzahlen kommen aus den Läufen vom 28.11.

Hinweis Filterreihenfolge: Nach Cap und `is_suspicious` können einzelne Bücher wieder unter 10 Reviews fallen. Der Cap ist ein Parameter (50/100/200/None) und kann deshalb nicht vor den iterativen Filter gezogen werden. Stattdessen: nach dem Cap zählen, wie viele Bücher unter 10 Reviews liegen, im Logbuch notieren, **nicht** erneut filtern (sonst ändert sich der Modellsatz je Cap).

---

## 4. Phase 0: gemeinsame Daten (alle zusammen, kritischer Pfad)

Ziel: Bis **So 29.11.** liegen alle Dateien vor, danach arbeiten die Module parallel. **Status 28.11.: 0a–0d sind durchgelaufen.**

### 0a. Bereinigung: `src/build_clean.py` (Roh-CSV → Parquet)

Schritte in dieser Reihenfolge:
1. Beide CSV laden. **Vorher Zeilen ohne `Title` entfernen** (in pandas passen NaN-Titel im Merge aufeinander und blähen die Tabelle auf; 208 Reviews), dann über `Title` joinen.
2. Zeilen ohne `review/score` oder `User_id` entfernen.
3. `review/time` (Unix-Sekunden) in Datum umwandeln; Reviews vor 1996 entfernen.
4. Dedupe auf (`User_id`,`Title`): vorher nach `review_date`, dann `Id` sortieren (die CSV-Reihenfolge ist nicht verlässlich), je Paar das früheste behalten (D3). Reihenfolge der Schritte 3 und 4 gegenüber früheren Zahlen geändert: Zahlen neu erfassen.
5. Spalten droppen: `Price`, `ratingsCount`, `description`, `image`, `previewLink`, `infoLink`, `profileName`, `review/text`, `review/summary`, `Id`, `authors`, `publisher`.
6. `review/helpfulness` ("7/7") vektorisiert in `helpful_yes`, `helpful_total` aufspalten (kein zeilenweises `apply`, das ist auf 2 Mio. Zeilen zu langsam). 7 Zeilen haben mehr Ja- als Gesamtstimmen; die Spalten werden nicht als Feature genutzt, deshalb unverändert.
7. `categories`: Klammern und Anführungszeichen strippen (alle Listen haben Länge 1). Top-20 nach Review-Anzahl bestimmen. Gruppe `category_group` ∈ {Top 20, `Other`, `Unknown`} (D8).
8. `publishedDate` → `pub_year`; unmögliche Jahre (< 1500 oder > 2026) auf NaN.
9. Als Parquet speichern (Stand 28.11.: `reviews_clean.parquet` 80,5 MB, `books_meta.parquet` 7,2 MB). Kleinere Dtypes (`category`, Integer-IDs) sind nur nötig, falls es doch ein Größenlimit gibt.

Ausgabe:
- `data/reviews_clean.parquet`: `Title`, `User_id`, `score` (int), `review_date`, `helpful_yes`, `helpful_total`
- `data/books_meta.parquet`: `Title`, `category_group`, `pub_year`

Spaltennamen im Roh-CSV haben Slashes (`review/score`, `review/time`, `review/helpfulness`): im Code immer in Anführungszeichen.

Außerdem: `.DS_Store` in `.gitignore`; `requirements.txt` ergänzen (`pandas`, `numpy`, `scipy`, `scikit-learn`, `imbalanced-learn`, `matplotlib`, `pyarrow`).

**Abgabe (D17, Variante A):** `reviews_clean.parquet` und `books_meta.parquet` kommen ins ZIP, das Abgabe-Notebook liest sie und führt 0b–0d sichtbar aus. Die Roh-CSV wird nicht vorausgesetzt. `data/` ist komplett gitignored: Dateien über Drive/Teams teilen, nicht über Git.

### 0b. M4: auffällige User (DBSCAN und Burst-Regel)

Zweck: User finden, deren Reviews wenig über den Geschmack sagen und viele Buchpaare erzeugen. Erst finden, dann entscheiden. **Keine Vergleichswerte vorhanden, deshalb „auffällig", nicht „Fake".**

User-Tabelle (1 Zeile = 1 User, nur User mit ≥ 10 Reviews in `reviews_clean`, das sind 20.104):
`n_reviews`, `score_std`, `pos_share` (Anteil Score ≥ 4), `max_reviews_per_day`.
Schiefe Features (`n_reviews`, `max_reviews_per_day`) vor dem Skalieren bei 99. Perzentil kappen, dann `StandardScaler`.

DBSCAN: `MinPts = 4`, `eps` über k-Distance-Plot (Knickbereich 0,25–0,35), gewählt `eps = 0,3`. Noise-Punkte = `dbscan_noise`. Sensitivität: eps 0,25 / 0,30 / 0,35 → 2.180 / 1.311 / 818 Noise-User.

**Ergebnis (28.11.):**
- 905 der 1.311 Noise-User haben ≤ 100 Reviews (zusammen 42.026 Reviews): DBSCAN findet mehr als „viele Reviews". Noise-User im Median: 64 Reviews, 12 am aktivsten Tag, Anteil Scores ≥ 4 von 0,67 (übrige: 15 / 5 / 0,88).
- Nur 254 der Noise-User haben ≥ 20 Reviews an einem Tag, DBSCAN ist also kein reiner Burst-Detektor. Umgekehrt sind 236 User mit ≥ 20 Reviews an einem Tag **nicht** Noise.
- **Grenze von DBSCAN:** Noise = keine ähnlichen Nachbarn. Gruppen, die sich gleich verhalten (Schwärme), bilden einen dichten Haufen und sind kein Noise.

**Burst-Regel (D7):** `burst` = ≥ 20 Reviews an einem Tag **und** `score_std` < 0,5. Das trifft 187 User (Grenze 10: 2.466, Grenze 50: 16). 490 User haben ≥ 20 Reviews an einem Tag; die 303 mit gemischten Scores bleiben drin, weil sie vermutlich ihre Bibliothek mit echten Meinungen eingetragen haben. Die Grenzen 20 und 0,5 sind Setzungen.

**Entscheidung D7:** `EXCLUDE_BURST = True`, `EXCLUDE_DBSCAN = False`. Alle Flags bleiben gespeichert, damit M1 das Ergebnis mit und ohne Ausschluss vergleichen kann.

Ausgabe: `data/user_flags.parquet` mit `User_id`, `n_reviews`, `max_reviews_per_day`, `score_std`, `dbscan_noise`, `burst`, `is_suspicious` (nur die 20.104 User mit ≥ 10 Reviews; User ohne Eintrag gelten als nicht auffällig).

### 0c. Filter und Split

1. Filter: User ≥ 5 und Buch ≥ 10 Reviews, **wiederholen bis stabil** (nach dem Buch-Filter kann ein User wieder unter 5 fallen, und umgekehrt: Kettenreaktion). Stand 28.11.: 8 Runden, Ergebnis 537.831 Reviews, 44.609 User, 10.698 Bücher. (Effekt von Cap/`is_suspicious` auf die Buchzahl: siehe Hinweis in Abschnitt 3.)
2. Spalten anhängen: `user_n_reviews` (Reviews pro User im gefilterten Satz), `is_suspicious`, `is_dbscan_noise`, `is_burst` (aus `user_flags.parquet` per `isin`), `like = score >= 4`.
3. **Split einmal:** `train_test_split` 80/20, `stratify=like`, `random_state=42` auf den Zeilen, als Spalte `split` ∈ {`train`,`test`}. Der Split wird **vor** dem Cap vergeben, damit sich das Cap-Experiment in M1 nicht auf den Split auswirkt. User kommen in beiden Teilen vor (gewollt, P1 braucht das), nur kein (User,Buch)-Paar (Dedupe).
4. **Modellsatz:** Spalte `in_model_set` = `user_n_reviews <= CAP` (Default 100) und `~is_suspicious`. Der Cap schließt User mit mehr als `CAP` Reviews **ganz** aus. M2, M3 und M3b verwenden `in_model_set` fest, M1 verändert den Cap selbst.

Stand 28.11.: 7.820 Reviews (1,5 %) von auffälligen Usern; über Cap 71.017 Reviews; Modellsatz 461.604 Reviews, 44.047 User, 10.698 Bücher, davon 1.905 Bücher mit < 10 Reviews (nur gezählt, nicht erneut gefiltert).

Ausgabe: `data/reviews_filtered.parquet` (537.831 Zeilen, alle Spalten inkl. `split`, `like`, `user_n_reviews`, `is_suspicious`, `is_dbscan_noise`, `is_burst`, `in_model_set`).

### 0d. Auswertungs-Kandidaten: `data/eval_candidates.parquet`

Siehe Abschnitt 5. Wird **einmal** erzeugt und von allen Modulen gelesen, damit die Zahlen vergleichbar sind. Format **lang**: eine Zeile pro User und Kandidat mit `set` ∈ {`test`, `val`} (5.000 Test-User, 2.000 Validierungs-User, disjunkt), `User_id`, `Title`, `is_hidden` (genau ein verstecktes Buch pro User), `position` (0–99, zufällig gemischt). 100 Kandidaten pro User, 700.000 Zeilen. Zeilen von Negativen sind Bücher des Modellsatzes, die der User nicht bewertet hat.

Stand 28.11.: 30.543 berechtigte User; Position des versteckten Buchs im Mittel 49,3 (Soll ≈ 49,5); alle versteckten Bücher haben mindestens ein gemochtes Train-Review (Cold-Start-Anteil 0 %).

**Akzeptanzkriterien Phase 0:** (a) Zahlen in Abschnitt 3 im Logbuch aktualisiert, (b) alle Dateien laden in unter einer Minute, (c) kein (User,Buch)-Paar in Train **und** Test (dieselben User dürfen und müssen in beiden Teilen vorkommen, P1 braucht das), (d) Stichprobe: die Position des versteckten Buchs in der Kandidatenliste ist zufällig (D13), (e) Cold-Start-Anteil der versteckten Bücher gezählt. **Stand 28.11.:** (c), (d), (e) erfüllt, (a) mit dem Logbuch erledigt; (b) Ladezeit noch nicht gemessen.

---

## 5. Gemeinsames Evaluationsprotokoll (alle Module)

Alle Methoden beantworten dieselbe Frage: **„Taucht ein verstecktes, gemochtes Buch in den Top 10 auf?"**

**Protokoll P1 (Pflicht, alle Module):**
1. Berechtigte User: im Modellsatz mit ≥ 1 gemochtem Test-Review und ≥ 1 gemochtem Train-Review (dieselben User kommen also in Train **und** Test vor; nur kein (User,Buch)-Paar in beiden). Daraus (Stand 28.11.: 30.543 User) per `SEED` zwei **getrennte** Gruppen ziehen: `N_EVAL_USERS = 5000` Test-User (`set=test`, nur für Endzahlen) und `N_VAL_USERS = 2000` Validierungs-User (`set=val`, nur fürs Tuning, D14).
2. Pro Test-User ein gemochtes **Test**-Review als `hidden_title` wählen (zufällig mit `SEED`). Bei den Validierungs-Usern wird **genauso** ein gemochtes **Test**-Review versteckt (andere User als die Test-User). Damit steht das versteckte Buch in keinem Tuning-Lauf in Matrix, Clustern oder Seeds, und kein Modul braucht Sonderlogik. Wir teilen die **User**, nicht die Daten: Mit den Validierungs-Usern wird getunt, die Endzahl kommt von den Test-Usern, deren versteckte Bücher nie für eine Entscheidung benutzt wurden (3-Wege-Split nach Toolkit).
3. 99 Negative: Bücher des Modellsatzes, die der User weder im Train noch im Test bewertet hat (gleichverteilt, `SEED`).
4. Die Methode sortiert diese 100 Kandidaten (Gleichstände nach D13). **HitRate@10** = Anteil der User, bei denen `hidden_title` in den Top 10 steht. Zusätzlich HR@5 und HR@20.
5. Seeds (die Bücher, aus denen empfohlen wird) = gemochte **Train**-Bücher des Users. Das versteckte Buch ist nie ein Seed.
6. Baselines: **Zufall** (HR@10 = 10 %) und **Popularität** (Kandidaten sortiert nach Anzahl gemochter Train-Reviews).

**Wichtig:** Die Popularitäts-Baseline wird bei gleichverteilten Negativen **stark** sein. Das ist ein ehrliches Ergebnis und gehört in die Diskussion. Wer sie nicht schlägt, sagt das offen. Gemessen: Alle versteckten Bücher haben ≥ 1 gemochtes Train-Review (kein Cold Start unter den versteckten Büchern), und sie stammen aus den Likes der User, sind also eher beliebt als die gleichverteilten Negative.

**Gleichstände (D13), für alle Module:** Viele Kandidaten haben denselben Score (M1: Score 0, M3/M3b: gleicher Cluster-Anteil). Regel: erst nach Popularität (Anzahl gemochter Train-Reviews) sortieren, dann zufällig mit `SEED`. Die Kandidatenliste wird vor dem Sortieren gemischt; `hidden_title` steht nie an fester Position. Sonst bevorzugt eine stabile Sortierung das Buch an Position 1 und HR@10 ist künstlich hoch.

**Statistische Unsicherheit:** Bei 5.000 Usern und HR ≈ 40 % beträgt das 95-%-Intervall etwa ±1,4 Prozentpunkte (1,96·√(p(1−p)/n)). Unterschiede unter ca. 2–3 Punkten sind Rauschen (beim Vergleich zweier Methoden auf denselben Usern ist die Schwelle wegen gepaarter Messung etwas niedriger). Intervall in jede Ergebnistabelle aufnehmen, ein Satz dazu auf die Folie.

**Protokoll P2 (optional, nur M1 und M3, weil günstig):** Volles Ranking über alle Modellsatz-Bücher minus bereits bewertete, HitRate@10 und @50.

Alle Methoden nutzen **nur Train-Daten** zum Fitten (Matrix, Cluster, Modell). Test-Reviews dienen nur zum Auswählen der versteckten Bücher.

---

## 6. M1: Jaccard (Buch–Buch über User)

**Frage:** Welche Bücher werden von denselben Leuten gemocht?

**Eingabe:** Train-Reviews des Modellsatzes, nur `like == 1` (D9). Binäre Matrix Bücher × User (sparse, `scipy.sparse`).

**Rechnung** (Kursdefinition): `Jaccard(A,B) = |User(A) ∩ User(B)| / |User(A) ∪ User(B)|`. Sparse: `inter = X @ X.T`, `union = n_A + n_B - inter`, Jaccard nur auf den nicht-leeren Einträgen. Im Notebook erklären, dass das dieselbe Formel ist wie `pairwise_distances(metric='jaccard')` und nur aus Speichergründen sparse gerechnet wird (eine dichte Matrix würde mehrere GB brauchen). Warum Jaccard und nicht SMC: gemeinsame Nullen (beide Bücher nicht gelesen) sagen nichts über Ähnlichkeit.

**Empfehlung:** Score eines Kandidaten = Summe der Jaccard-Werte zu den Seeds des Users (Variante: Maximum). Bereits bewertete Bücher ausschließen. Kandidaten ohne Matrixeintrag: Score 0.

**Parameter (Tuning-Teil für die Folie):**
- `CAP` ∈ {50, 100, 200, None}: Welche User fließen in die Matrix? Für 200 und None aus dem gefilterten Satz vor dem Cap bauen. **Die Eval-User bleiben immer dieselben** (aus dem Modellsatz mit Cap 100).
- Aggregation der Seeds: `sum` vs. `max`.
- **Ausschluss-Experiment (D7):** Matrix ohne Ausschluss / ohne Burst-User / ohne Burst- und DBSCAN-Noise-User (Spalten `is_burst`, `is_dbscan_noise`). Eval-User bleiben dieselben.
- **Tuning nur auf den 2.000 Validierungs-Usern** (D14: das versteckte Buch ist wie bei den Test-Usern ein gemochtes Test-Review, also nie in der Matrix). Die beste Kombination wird **einmal** auf den 5.000 Test-Usern ausgewertet. Tabelle: HR@10 je Kombination auf Validierung (optional daneben die Testwerte nur zur Information, nicht zur Auswahl).

**Ausgaben:** Matrixgröße und Dichte, Verteilung der Jaccard-Werte, 3 Beispiel-Empfehlungen mit Titel und Kategorie, HR@10/5/20 nach P1 mit 95-%-Intervall, Vergleich zu Baselines.

**Diskussion:** Dünne Daten, Cold Start (neue Bücher haben keine Matrixzeile), Power-User-Verzerrung (Vorher/Nachher mit Cap), überraschende Treffer über Genregrenzen.

**Checkliste:**
- [ ] Matrix nur aus Train-Reviews
- [ ] Seeds ohne das versteckte Buch
- [ ] Cap-Vergleich in einer Tabelle, getunt nur auf Validierungs-Usern
- [ ] Gleichstände nach D13
- [ ] Beispiele inhaltlich interpretiert

---

## 7. M2: Like ja/nein (Klassifikation)

**Frage:** Wird dieser User dieses Buch mögen?

**Eingabe:** Modellsatz, 1 Zeile = 1 Review, Ziel = `like`.

**Features** (nur Infos, die **vor** dem Review bekannt sind):

| Feature | Quelle |
|---|---|
| `user_avg_score`, `user_score_std`, `user_positive_ratio` | Scores des Users |
| `user_review_count` | Anzahl Train-Reviews des Users (Zählen ist kein Label-Leck, alle Train-Zeilen zählen) |
| `book_avg_score`, `book_positive_ratio`, `book_review_count` | Scores des Buches (Count wie oben) |
| `user_cat_avg`, `user_cat_count` | Durchschnittsscore des Users in der **Kategorie-Gruppe dieser Zeile** und Anzahl der dafür verwendeten Reviews (beide aus derselben Quelle, also out-of-fold, damit Wert und Anzahl zusammenpassen; im Train sind die Anzahlen dadurch etwas kleiner als im Test, als bekannte Unschärfe in der Diskussion erwähnen) |
| `category_group` | OneHot (22 Gruppen) |

Fallbacks: `user_cat_avg` fehlt oder Gruppe `Unknown` → `user_avg_score`, `user_cat_count = 0`. Unbekannter User/Buch im Test → globaler Train-Durchschnitt.

**Wichtig, Leckage:** Alle **score-basierten** Features der **Train-Zeilen** werden **out-of-fold** berechnet (Train in 5 Folds, jede Zeile bekommt ihre Werte nur aus den anderen 4 Folds). Test-Zeilen und Kandidaten bekommen die Werte aus dem **gesamten** Train-Teil. Sonst steht bei Usern mit wenigen Reviews der eigene Score im Feature.

**Modelle (Toolkit):** DecisionTree, RandomForest, KNN, GaussianNB (GaussianNB am besten ohne die OneHot-Spalten rechnen oder die Schwäche nennen: binäre Features sind nicht normalverteilt). **Baselines:** Mehrheitsklasse, Regel „User-Durchschnitt ≥ 4", Regel „Buch-Durchschnitt ≥ 4".

**Pipeline:** `imblearn.pipeline.Pipeline([Scaler, Sampler, Modell])`, Sampler = `RandomUnderSampler` oder `RandomOverSampler` (nur im Train, nie im Test). Für KNN/RF auf Train-Subsample ≤ 100k (stratified) tunen; Features **vorher** auf dem vollen Train berechnen.

**Tuning:** `GridSearchCV(cv=5, scoring=D10)`, nie auf Test. Beispielgitter (anpassen):
- DecisionTree: `max_depth` [3, 5, 10, 20, None], `min_samples_leaf` [1, 5, 10, 20], `criterion` [gini, entropy]
- RandomForest: `n_estimators` [50, 100, 200], `max_depth` [5, 10, 20, None], `min_samples_leaf` [1, 5, 10]
- KNN: `n_neighbors` [1, 3, 5, 7, 11, 15, 20], `weights` [uniform, distance], `metric` [euclidean, manhattan]

**Auswertung** (Test **einmal** am Ende): Confusion Matrix, Precision/Recall/F1 je Klasse, ROC/AUC, Vergleichstabelle inkl. Baselines. **Accuracy allein ist wertlos** (Baseline 80 %). Zusätzlich:
- **Ablation:** Modell mit und ohne `user_cat_*`. Hat der Trick geholfen? (Fiction ≈ 25 % der Reviews, der Gewinn liegt vermutlich außerhalb von Fiction; auch ohne Fiction auswerten.)
- Learning Curve, Feature Importance (Bäume).
- Empfehlungs-Test nach P1: `predict_proba` für die 100 Kandidaten, sortiert (Gleichstände nach D13). **Achtung:** M2 lernt „mag der User ein Buch, das er gelesen hat?" (80 % Ja), P1 fragt „welches ungelesene Buch mag er?". Das sind zwei verschiedene Fragen. Ergebnis ehrlich einordnen (vermutlich nahe an der Popularität) und in der Diskussion benennen.

**Warnsignal:** AUC > 0,95 oder F1 fast perfekt → Leckage suchen.

**Diskussion:** Features sind Durchschnitte, keine echte User–Buch-Beziehung. Nur User mit Historie (Cold Start). Restschwäche: Out-of-fold-Features in der Cross-Validation des Tunings sind nicht perfekt sauber (der Test-Teil schon). Zeit-Split als mögliche Verbesserung.

**Checkliste:**
- [ ] Split aus Phase 0, nichts neu gesplittet
- [ ] Score-Features Train out-of-fold, Test aus dem ganzen Train
- [ ] Fallbacks dokumentiert
- [ ] Baselines inkl. Regeln in der Tabelle
- [ ] Ablation mit/ohne `user_cat_*`
- [ ] Learning Curve und Feature Importance

---

## 8. M3: Buch-Clustering (K-Means)

**Frage:** Welche Bücher sind sich ähnlich, ohne User zu fragen?

**Eingabe:** 1 Zeile = 1 Buch des Modellsatzes, Werte nur aus Train-Reviews: `avg_score`, `score_std` (NaN → 0), `review_count` (bei 99. Perzentil kappen), `pos_ratio`, `category_group` (OneHot, 22 Spalten). Optional `pub_year` (Ausreißer bereinigt, fehlend mit Median füllen).

**Normalisierung zwingend** (`StandardScaler` oder `MinMaxScaler`). Achtung: 22 OneHot-Spalten wiegen in der euklidischen Distanz mehr als 4 numerische. Beide Varianten rechnen (mit/ohne Kategorie) und vergleichen.

**K-Means:** `k` = 2 bis 15, `n_init=10`, SSE-Plot (Elbow). Clusterprofile (Mittelwerte je Cluster, häufigste Kategorie, Größe) und benennen.

**Empfehlung:** Kandidaten-Score = Anteil der Seeds des Users im selben Cluster, Gleichstand nach D13. Nach P1 (und P2) auswerten. `k` wird per Elbow gewählt, nicht nach HR@10 (sonst Tuning auf Test).

**Diskussion:** Cluster bilden vermutlich vor allem Kategorie und Beliebtheit ab (grob), dafür Cold-Start-tauglich (neues Buch ohne Reviews bräuchte nur Metadaten). Vergleich mit M1: inhaltlich ähnlich vs. von denselben Leuten gemocht.

**Checkliste:**
- [ ] Aggregate nur aus Train
- [ ] Elbow-Plot, `k` begründet
- [ ] Mit/ohne Kategorie verglichen
- [ ] Cluster benannt und visualisiert
- [ ] Empfehlungsbeispiel und HR@10

---

## 8b. M3b: Leser-Gruppen (K-Means auf der User-Tabelle), Ergänzung zu M3

M3 bleibt wie beschrieben (einfache Übung, Buch-Tabelle). M3b ist eine **zusätzliche** Variante auf der anderen Tabelle: 1 Zeile = 1 User.

**Frage:** Welche Arten von Lesern gibt es, und was liest die Gruppe gern?

**Eingabe:** 1 Zeile = 1 User des Modellsatzes, Werte nur aus **Train-Reviews**: Anteil der Reviews je `category_group` (22 Werte, Summe 1). Optional zusätzlich `user_avg_score` und `user_review_count` (bei 99. Perzentil kappen). User mit sehr wenigen Train-Reviews haben instabile Anteile: Mindestanzahl festlegen (z. B. ≥ 5 Train-Reviews) und dokumentieren.

**Vorab prüfen:** Die Vektoren werden von `Fiction` (≈ 25 %) und `Unknown` dominiert. Verteilung ansehen, Varianten vergleichen (mit/ohne `Unknown`, ggf. ohne `Fiction`-Spalte). Normalisierung begründen (Anteile liegen schon in 0–1, optionale Zusatzspalten brauchen einen Scaler).

**K-Means:** `k` = 2 bis 12, `n_init=10`, Elbow-Plot. Clusterprofile (Mittelwerte je Cluster, Top-Kategorien, Größe) und die Cluster als **Leser-Typen benennen** (Beispiel für den Business Case: „Krimi-Leser", „Sachbuch-Leser").

**Empfehlung:** Gruppe des Users bestimmen, Kandidaten-Score = Beliebtheit des Buches **innerhalb dieser Gruppe** (Anzahl gemochter Train-Reviews der Gruppenmitglieder), Gleichstand nach D13. Nach P1 auswerten. Entscheidende Frage: schlägt die Gruppen-Popularität die globale Popularität?

**Diskussion:** Business-Nutzen (Zielgruppen, Marketing), vermutlich nahe an der Popularität, Cold Start für User ohne Historie, Cluster hängen stark an der Kategorie-Einteilung (D8).

**Checkliste:**
- [ ] Anteile nur aus Train
- [ ] Mindestanzahl Reviews je User begründet
- [ ] Elbow-Plot, `k` begründet (nicht nach HR@10)
- [ ] Cluster als Leser-Typen benannt
- [ ] HR@10 nach P1 mit Baseline „globale Popularität"

---

## 9. Leckage-Checkliste (vor jeder Abgabe durchgehen)

1. Split genau einmal (Phase 0), danach nichts neu gesplittet.
2. Keine Score-Statistik der Test-Zeilen in Features, Matrix, Clustern oder Gruppenzählungen.
3. Train-Features out-of-fold (M2); Test/Kandidaten aus ganzem Train.
4. Kein (User,Buch)-Paar in Train **und** Test (Dedupe vor dem Split).
5. Jaccard-Matrix und Cluster aus Train; verstecktes Buch kein Seed.
6. Resampling nur im Train (imblearn-Pipeline).
7. Kein Tuning auf den Test-Usern; ihre Testdaten nur einmal pro Modell für die Endzahl.
8. Verdächtig gute Zahl → zuerst Leckage suchen.
9. Gleichstände immer nach D13 auflösen; `hidden_title` nie an fester Position.
10. Tuning (M1-Cap, Aggregation, Ausschluss) nur auf Validierungs-Usern, nicht auf den Test-Usern.

---

## 10. Notebook und Abgabe

- **Abgabe-Notebook:** `notebooks/main.ipynb`, **selbständig** (keine Imports aus `src/`; Hilfsfunktionen als Zellen einfügen), läuft in wenigen Minuten, liest nur die Dateien aus `data/` (Variante A, D17: `reviews_clean.parquet`, `books_meta.parquet`). Die Roh-CSV wird nicht vorausgesetzt.
- **Entwicklungs-Notebooks** (je Person): `notebooks/m1_jaccard.ipynb`, `m2_like.ipynb`, `m3_clustering.ipynb` (M3 und M3b). Nicht mehrere Leute im selben `.ipynb` (Merge-Konflikte).
- Altes aufräumen: `notebooks/ws1_regression_classification.ipynb` und die zwei alten `documents/ws*.md` nach `archive/` verschieben. Den Join/Drop-Code daraus in `src/build_clean.py` übernehmen.
- `CLAUDE.md` anpassen: Tabelle der Dokumente auf diese Datei und die zwei Toolkits.
- Jede Entscheidung im Notebook in einer kurzen Markdown-Zelle begründen (englisch).
- Vor Abgabe: Notebook auf einem frischen Rechner/Ordner aus dem ZIP durchlaufen lassen. Laufzeit notieren.

---

## 11. Zeitplan

| Zeitraum | Ziel |
|---|---|
| Fr 27.11. – So 29.11. | Phase 0 (Bereinigung, M4, Filter, Split, Eval-Kandidaten) **erledigt am 28.11.**; Variante A (D17) entschieden. Offen: Upload-Limit bei Yannik/Moodle erfragen |
| Mo 30.11. – Do 03.12. | M1, M2, M3 (und M3b) parallel; erste Zahlen im Logbuch |
| Fr 04.12. – Sa 05.12. | Gemeinsame Auswertung (P1), Ablation, Diskussionspunkte, Plots |
| So 06.12. – Mo 07.12. | Slides, Walkthrough üben, Notebook zusammenführen und frisch durchlaufen lassen |
| Di 08.12. | Abgabe, **Ziel 18:00** (Frist 23:59; Verspätung = 0,3 Notenabzug) |
| Do 10.12. | Präsentation, 08:15–11:30 |

---

## 12. Zuordnung zu Yanniks Folienabschnitten

| Abschnitt (Dozent) | Material |
|---|---|
| Use/Business Case | Abschnitt 1: Recommender, mehrere Wege, ein gemeinsamer Test |
| Nature of the Data | Abschnitt 3 (Tabellen), Plots: Score-Verteilung, Reviews pro User/Buch, pro Jahr, Top-Kategorien, Missing Values |
| Preprocessing | Abschnitt 4 (Dedupe, Filter, Cap/DBSCAN, Kategorien, Split) mit Begründungen |
| Data Mining | M1 (Jaccard) und M2 (Like) ausführlich; M3 (Buch-Cluster), M3b (Leser-Gruppen), M4 (DBSCAN) je eine Folie; warum diese Methoden |
| Parameter Tuning | M1: Cap × Aggregation (auf Validierungs-Usern); M2: GridSearchCV je Modell; M3/M3b: Elbow-`k` |
| Evaluation | P1-Tabelle mit 95-%-Intervallen („Unterschiede unter 2–3 Punkten sind Rauschen"), Baselines, M2-Metriken (F1/AUC), Ablation; „Did others also work on the data?": 1–2 Kaggle-Notebooks zum Datensatz als Vergleichswerte suchen (optional) |
| Discussion | Schwierigkeit, Imbalance, Popularitäts-Baseline, Cold Start, Sparsity (nur 4,4 % der User bleiben), Power-User, Grenze von DBSCAN (Schwärme), Verbesserungen (Zeit-Split, mehr Features) |

**Zeitbudget 10 Minuten (Vorschlag):** Business Case + Daten 2 Min, Preprocessing 1,5, M1 2, M2 2, M3/M3b/M4 zusammen 1,5, Evaluation und Diskussion 1. Jede Person erklärt ihren eigenen Teil; alle müssen den ganzen Code erklären können.

---

## 13. Logbuch (hier eintragen)

- 27.11.: Plan neu aufgesetzt (ein gemeinsamer Plan statt WS1/WS2). Entscheidungen D1–D12 siehe Abschnitt 2.
- 27.11. (abends): Plan nach externem Review überarbeitet. Korrigiert: Akzeptanzkriterium 0c (User dürfen in Train und Test vorkommen), Gleichstand-Regel D13, Dedupe nach Datum sortiert (D3), kleine Dtypes für Parquet, Tuning von M1 nur auf Validierungs-Usern (D14), Konfidenzintervall in Evaluation, GaussianNB-Hinweis, Hinweis zu M2 vs. P1, Prüfung ob DBSCAN mehr als Power-User findet (D7), Hinweis Filterreihenfolge, Präsentationsfokus (D15). Ergänzt: M3b (Leser-Gruppen) neben M3. Verworfen: Hybrid-Ranker als Modul, Dendrogramm.
- 28.11.: Phase 0a im Notebook gebaut. Join-Fehler: Zeilen ohne Title passten im pandas-Merge aufeinander, deshalb vorher Title-NaN entfernt (208 Reviews). Zeilen: 3.000.000 → 2.999.792 → 2.438.018 (ohne Score/User) → 2.437.999 (vor 1996) → 2.115.793 (Dedupe, 322.206 entfernt). `pub_year` gültig 88,2 % (1500–2026). Kategorien: Fiction 25,3 %, Other 24,1 %, Unknown 17,9 %. Zellen wie `df = df[...]` sind nicht wiederholbar: Notebook immer mit „Restart and Run All".
- 28.11.: KI-Nutzung ist erlaubt (Gruppe). KI-Regel in Abschnitt 0 ersetzt: jede Person muss jede Zeile erklären können.
- 28.11.: Phase 0b (DBSCAN). 20.104 User mit ≥ 10 Reviews. MinPts = 4, eps 0,25 / 0,3 / 0,35 → 2.180 / 1.311 / 818 Noise, gewählt 0,3. 905 Noise-User mit ≤ 100 Reviews (42.026 Reviews). Noise im Median 64 Reviews, 12 am Spitzentag, Anteil ≥ 4 von 0,67 (übrige 15 / 5 / 0,88). Grenze von DBSCAN: Schwärme sind kein Noise (236 User mit ≥ 20 Reviews/Tag nicht markiert). Zuerst Entscheidung „Noise oder Burst ausschließen" (1.547 User), nach externem Review geändert: **D7 = nur Burst-User (≥ 20 Reviews/Tag und Streuung < 0,5), 187 User**; 303 Burst-User mit gemischten Scores bleiben drin. DBSCAN-Noise bleibt als Flag und wird in M1 als Experiment verglichen. `user_flags.parquet`: 20.104 Zeilen.
- 28.11.: Phase 0c. Filter (User ≥ 5, Buch ≥ 10) brauchte 8 Runden: 2.115.793 / 1.008.954 User / 206.710 Bücher → 537.831 / 44.609 / 10.698 (Runden 2–7 entfernen noch ca. 64.000 Reviews). Like 80,5 %. Split 430.264 / 107.567, Like je 80,5 %, 80,7 % der User in Train und Test. Markierte Reviews 7.820 (1,5 %), über Cap 71.017 (13,2 %). Modellsatz (Cap 100): 461.604 Reviews, 44.047 User, 10.698 Bücher; 1.905 Bücher mit < 10 Reviews. Plan-Zahlen vom 27.11. (666.049 / 53.232 / 33.487) waren veraltet (vermutlich Zählung vor dem iterativen Filter). D16: Spalte `in_model_set`.
- 28.11.: Phase 0d. Berechtigte User 30.543; 5.000 Test und 2.000 Validierung; 700.000 Zeilen im langen Format; Position des versteckten Buchs gleichverteilt (Mittel 49,3); Cold-Start-Anteil der versteckten Bücher 0 %. Geändert nach externem Review (D14): Validierungs-User verstecken wie die Test-User ein **Test**-Review, damit kein Modul das Buch beim Tuning „vergessen" muss.
- 28.11.: D17: Abgabe Variante A. Die 50-MB-Grenze war nur ein eigener Richtwert, kein Limit der Aufgabenstellung. `reviews_clean` 80,5 MB, `books_meta` 7,2 MB. Offen: bei Yannik/Moodle nach einem Upload-Limit fragen.
- Offen: D9, D10; Cap × Ausschluss-Experiment in M1; Paar-Anteil der Power-User neu berechnen.
- 29.11.: M2 Klassifikation (Step 12, Test-Evaluation). Kein Leck (kein AUC > 0,95). Ergebnisse auf dem Test-Split (Modellsatz, 92.347 Reviews):

  | Modell | Accuracy | F1-macro | F1 (Like=0) | ROC AUC |
  |---|---|---|---|---|
  | RandomForest | 0,792 | 0,736 | 0,614 | **0,894** |
  | DecisionTree | 0,781 | 0,726 | 0,602 | 0,888 |
  | KNN | 0,787 | 0,729 | 0,603 | 0,885 |
  | GaussianNB | 0,821 | **0,751** | **0,618** | 0,875 |
  | Regel user_avg ≥ 4 | 0,807 | 0,730 | 0,585 | 0,839 |
  | Mehrheitsklasse | 0,800 | 0,445 | 0,000 | 0,500 |

  Beste GridSearch-Params: RF {max_depth: None, min_samples_leaf: 5, n_estimators: 200}, CV AUC 0,8904; KNN {metric: manhattan, n_neighbors: 20, weights: distance}, CV AUC 0,8804. Beobachtungen: (a) RF gewinnt auf AUC; (b) GaussianNB hat trotz niedrigstem AUC den besten F1-macro und F1(Like=0) — besser kalibrierte Schwelle bei 0,5; (c) Alle Modelle schlagen die user_avg-Regel (AUC 0,839), Gewinn ist real aber nicht dramatisch; (d) max_depth=None beim RF unkritisch (Averaging über 200 Bäume verhindert Overfitting). GaussianNB im Notebook als optionalen Exkurs gekennzeichnet (nicht im Kurs, kein Tuning, Vergleichspunkt für probabilistischen Ansatz).
- *(hier ab jetzt: Datum, Ergebnis, Zahl, offene Frage)*
- 29.11.: M2 Notebook (`notebooks/m2_like.ipynb`) fertiggestellt. Code-Entscheidung Step 1: `fillna('Unknown')` nach dem category_group-Join durch `assert ... == 0` ersetzt — da `reviews_filtered` und `books_meta` aus demselben Phase-0a-Inner-Join stammen, ist jeder Titel in beiden Dateien garantiert vorhanden; NaN kann strukturell nicht auftreten. Gleiche Änderung in Step 16 (Kandidaten-Join). Assert dokumentiert die Garantie explizit statt sie stillschweigend zu umgehen.
- 29.11.: M2 P1-Ergebnis (Step 16). HR@10: Random 0,100 / Popularität 0,618 / RF 0,492 (±0,014, 95%-CI) / DT 0,491 / KNN 0,423 / GaussianNB 0,358. Val- und Test-Zahlen nah beieinander (kein Overfitting auf Val). Kein Modell schlägt Popularität — strukturell erwartet: M2 lernt „mag User Bücher generell?", nicht „welches ungelesene Buch passt?". Popularitäts-Baseline profitiert davon, dass versteckte Bücher gelikte (also eher beliebte) Bücher sind, Negative zufällig. Modell-Reihenfolge nach HR@10 weicht leicht von AUC ab (DT ≈ RF), weil HR@10 Ranking-Qualität auf 100 Kandidaten misst, AUC threshold-unabhängig ist.
- 29.11.: M2 Feature Importance (Step 15, RF MDI). Top-3: user_positive_ratio 0,2215 > user_cat_avg 0,1932 > user_avg_score 0,1886. Überraschung: user_cat_avg schlägt user_avg_score → validiert Feature-Engineering-Entscheidung. Ratio informativer als Durchschnitt (binäres Signal trennt Klassen besser). One-Hot-Spalten fast unsichtbar (MDI-Bias gegen binäre Features); Kategorie-Info steckt trotzdem im Modell via user_cat_avg.
- 29.11.: M2 Learning Curve (Step 14). DecisionTree (beste Params) auf Subsample (10k–80k Rows). Train AUC ~0,895 (flach), CV AUC steigt von ~0,856 auf ~0,874 → Gap schrumpft von ~0,039 auf ~0,020. Gesundes Muster: mehr Daten reduzieren Overfitting, Kurven noch nicht im Plateau. Voll-Trainingsset (369k) dürfte Gap weiter schließen.
- 29.11.: M2 Ablation (Step 13). DecisionTree mit besten Hyperparametern, 31 vs. 29 Features: AUC 0,8879 (mit user_cat_*) vs. 0,8856 (ohne) → Delta +0,0023. user_cat_avg und user_cat_count helfen, Effekt ist klein. Erklärung: User, die hauptsächlich ein Genre lesen, haben fast identischen Kategorie- und Gesamt-Durchschnitt; Gewinn entsteht nur bei Viellesern mit gemischtem Geschmack. Feature-Engineering-Entscheidung war korrekt.
- 05.12.: M1 Notebook überarbeitet (Korrekturen, Vereinfachung, Ausgaben). Alle Änderungen in `notebooks/m1_jaccard.ipynb`:
  - **Korrekturen:** Section-1-Markdown „Three files" → „Four files"; `ci95`-Docstring „Wilson" → „normal approximation (Wald)"; „10 % exactly" → „expected 10 %"; ±CI-Spalte in Tuning-Tabelle ergänzt; `'Random'` → `'Random (expected)'` in Ergebnistabelle; Cold-Start-Aussage in der Diskussion abgeschwächt („popular cold-start book can rank relatively high"); „any method that beats it"-Formulierung entschärft; Checkliste korrigiert; Leakage-Assert-Zelle eingefügt (hidden book ∉ seeds); Beispiel-Output um Seed-Bücher erweitert; `jac-s7-md` CI-Beispiel auf tatsächliche Werte korrigiert (HR ≈ 62 %/86 % statt 40 %).
  - **Vereinfachung (Hausstil m2):** `hit_rate_at` + `ci95(df, k)` ersetzt durch `hit_rates(df)` (einmaliges Sortieren, alle k) + `ci95(hr, n)` (Skalarfunktion); `n_val`/`n_test` einmal in Section 5 definiert; Endtabelle als `rows`-Dict → `pd.DataFrame(rows).T.round(3)` gebaut; `pairwise_distances`-Verifikationszelle entfernt (nicht im Toolkit gelehrt).
  - **Ausgaben:** `Book metadata`-Print mit Kontexthinweis ergänzt; nutzloses `score_candidates defined.` entfernt, Seeds-Print erklärt warum ohne Cap; `±CI@10` für Random auf `NaN` geändert (theoretischer Wert, kein gemessener).
  - **Titel-Zelle:** Neu geschrieben mit „Core idea" (Leser-Überlappungs-Intuition), Pipeline-Tabelle, SMC-Erklärung aus der Zelle herausgenommen (zu lang).
- 05.12.: M1 Methodenwahl Jaccard vs. SMC. SMC (Simple Matching Coefficient) ist im Toolkit als Alternative für binäre Daten gelistet. Für die Buch-Matrix wäre SMC falsch: 99,9 % der Einträge sind Null (User hat Buch nicht gelesen). SMC zählt gemeinsame Nullen als Ähnlichkeitssignal → zwei Nischen-Bücher, die kaum jemand gelesen hat, würden fälschlich als sehr ähnlich gewertet. Jaccard ignoriert gemeinsame Nullen, misst nur die Schnittmenge der Fans. Begründung im Präsentations-Kontext: kurz bei D9 erwähnen (Methode aus Toolkit, bewusste Wahl gegenüber SMC).
- 05.12.: M1 Endergebnis (Test, 5.000 User). Beste Params (Val): CAP=200, exclusion=none, agg=sum (HR@10 Val 87,10 %, ±1,47 pp). Test: HR@5 82,7 % / HR@10 86,5 % (±0,9 pp) / HR@20 90,0 %. Popularitäts-Baseline HR@10 61,6 %. Jaccard schlägt Popularität um ~25 pp — weit außerhalb des CIs. Referenz-Snapshot gespeichert in `memory/m1_results_snapshot.md`.

---

## 14. Optionen am Ende (nicht eingeplant)

Nur wenn **alles andere bis 04.12. fertig** ist:
- **User-basiertes KNN mit Jaccard** als Variante zu M1 (ähnlichste k User, deren gemochte Bücher empfehlen). Nur pro Eval-User eine Zeile rechnen, nicht die volle User×User-Matrix.

Nur als **Ausblick in der Diskussion** (nicht im Kurs, nicht umsetzen): Hybrid-Modell, das die Ergebnisse von M1/M3 als Features nutzt (Leckage-aufwendig), Matrix Factorization/SVD, Association Rules, Zeit-Split.
