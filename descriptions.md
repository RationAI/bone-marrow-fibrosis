# Popisy vizualizácií KD133_MF3

Nasledujúce texty sú pripravené na použitie ako descriptions v MLflow. Existujúce MLflow runy týmto dokumentom nemeníme.

## 1. Predikované kategórie zobrazené na fibróznych vláknach

**Navrhovaný názov:** KD133_MF3 — fibrózne vlákna podľa kategórie predikovanej rozhodovacím stromom

**Description:**

Vizualizácia preparátu KD133_MF3 zobrazuje existujúce segmentované a vyčistené fibrózne vlákna, farebne rozlíšené podľa kategórie MF predikovanej pre príslušnú obrazovú dlaždicu. Rozhodovací strom priraďuje kategóriu celej dlaždici na základe piatich morfologických príznakov vláknovej masky. Táto predikcia sa následne prenesie iba na pixely vyčistených vlákien; ostatné pixely zostávajú bez farebnej vrstvy. Farba preto označuje kategóriu dlaždice, v ktorej sa vlákno nachádza, nie samostatnú klasifikáciu každého vlákna.

Vrstvy MF0–MF1, MF1, MF2, MF2–MF3 a MF3 sú exportované ako samostatné binárne pyramídové TIFF súbory a zobrazené nad pôvodným obrazom s priehľadnosťou 0,55. Celková predikcia preparátu je MF3: ide o najpočetnejšiu kategóriu medzi 427 analyzovanými dlaždicami, s 206 dlaždicami (48,24 %). Referenčné označenie preparátu je MF3. Referenčný štítok nebol použitý ako vstup modelu a preparát KD133_MF3 nebol súčasťou jeho tréningovej množiny.

ReportFast vytvára HTML report a session pre xOpat v3 z už existujúcich TIFF výstupov. Pri tvorbe tohto reportu sa model ani segmentácia nespúšťali znova.

**Publikovaný report:** [MLflow run 46f12a1c49f14d2faa0fdd9a04b3c153](https://mlflow.rationai.cloud.trusted.e-infra.cz/#/experiments/147/runs/46f12a1c49f14d2faa0fdd9a04b3c153)

**Zdrojový predikčný export:** `e61528ae02e44f2282f71c8d53b4d626`

## 2. Priestorová mapa predikovaných kategórií celých dlaždíc

.

ReportFast vytvára HTML report a session pre xOpat v3 z už existujúcich TIFF výstupov. Pri tvorbe tohto reportu sa model ani export predikcií nespúšťali znova.

**Publikovaný report:** [MLflow run 1923c915eb2e4913a57fd10a8848d235](https://mlflow.rationai.cloud.trusted.e-infra.cz/#/experiments/147/runs/1923c915eb2e4913a57fd10a8848d235)

**Zdrojový predikčný export:** `fd727f9483d64ea99c6498b5628b70d8`

## Ako vznikli predikcie v oboch vizualizáciách

Použitý model je `DecisionTreeClassifier` zo scikit-learn, uložený v MLflow rune `3fc89034a99f4460be1afc95c9bdcd19`. Strom sa naučil prahové rozhodovacie pravidlá nad týmito piatimi príznakmi každej dlaždice:

| Príznak | Význam v implementácii |
| --- | --- |
| `fiber_ratio` | Podiel pixelov vyčistených vlákien voči ploche platného tkaniva. |
| `skeleton_length` | Počet pixelov skeletonu vyčistenej vláknovej masky. |
| `intersections` | Počet súvislých oblastí kandidátnych bodov vetvenia skeletonu; nejde o ručne anotované priesečníky. |
| `max_component_size` | Plocha najväčšej súvislej komponenty vyčistenej masky v pixeloch. |
| `median_component_size` | Medián plôch súvislých komponentov vyčistenej masky v pixeloch. |

Model bol trénovaný na 8 067 dlaždiciach zo 14 tréningových preparátov. Maximálna hĺbka stromu bola 4, minimálny počet tréningových vzoriek v liste 20, kritérium delenia Gini, váhy tried `balanced` a `random_state=42`. Príznaky viazané na počet pixelov vyžadujú porovnateľné rozlíšenie; predikčný skript kontroluje zhodu MPP s tréningom v tolerancii 1 %.

Tréningové štítky boli odvodené zo sufixu názvu preparátu. Každá dlaždica prevzala štítok celého preparátu, nie individuálnu anotáciu svojej lokálnej oblasti. Rozsahy MF0–MF1 a MF2–MF3 boli zachované ako samostatné kategórie. Model ich nespracúva ako číselné priemery ani ako ordinálnu regresiu.

Pre KD133_MF3 boli príznaky načítané z exportu preparátu `52fd9c77a58f4f3ebe8ea0c3568616e9`. Model predikoval kategóriu pre každú platnú dlaždicu. Výsledná kategória preparátu sa určila podľa najvyššieho počtu dlaždíc bez váženia plochou alebo pravdepodobnosťou; prípadná remíza sa uvádza explicitne. MF3 má v tomto prípade najviac hlasov, ale menej než polovicu všetkých dlaždíc.

Pri prekrytí dlaždíc sa použije kategória poslednej dlaždice v poradí podľa súradníc `read_y0` a `read_x0`. Oblasti bez predikcie zostávajú bez kategórie. Obe vizualizácie používajú rovnaké počty predikcií; líšia sa tým, či farba pokrýva celú dlaždicu alebo iba existujúcu vláknovú masku.

| Kategória | Počet dlaždíc | Podiel | Farba |
| --- | ---: | ---: | --- |
| MF0–MF1 | 37 | 8,67 % | Modrá (`#3498db`) |
| MF1 | 77 | 18,03 % | Zelená (`#2ecc71`) |
| MF2 | 94 | 22,01 % | Žltá (`#f1c40f`) |
| MF2–MF3 | 13 | 3,04 % | Oranžová (`#e67e22`) |
| MF3 | 206 | 48,24 % | Červená (`#e74c3c`) |

## Interpretácia a podklady

Ide o experimentálne vizualizácie predikcií modelu trénovaného so štítkami na úrovni preparátu. Farebné oblasti nepredstavujú lokálne anotácie patológa. Zhoda výslednej kategórie MF3 s referenčným označením tohto jedného preparátu sama osebe nepreukazuje presnosť modelu. Uložené tréningové metriky boli vypočítané na tréningových dátach, nie na nezávislej testovacej množine.

Popisy vychádzajú z uložených metadát modelu v `outputs/fibres_decision_tree/3fc89034a99f4460be1afc95c9bdcd19/model_metadata.json`, zo súhrnov predikčných exportov a z implementácií `postprocessing/fibres_decision_tree.py`, `postprocessing/fibres_predict_slide.py` a `preprocessing/masks/fibres_and_bone_lvl1.py`.
