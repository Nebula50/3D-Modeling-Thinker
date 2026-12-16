# 3D Modeling Thinker 0.21.0 • technická správa

## Čo sa podarilo overiť

Na 30 rôznych zadaniach v desiatich kategóriách prešlo všetkých 33 tlačových dielov kontrolou geometrie, exportom a skutočným importom a slicovaním v Bambu Studio 02.09.02.65. Tri farebné zostavy sa otvorili ako dvojdielne modely. Pri stavoch review sa čaká na kontrolu človekom. Na tlač bez AMS sa používa model.3mf každého jednotlivého dielu. Žiadny G-code nebol odoslaný na tlačiareň. Fyzická tlač ani publikovanie neprebehli.

| Výstup kontrolnej dávky | Výsledok |
|---|---:|
| Samostatné modely / tlačové podložky | 30 / 33 |
| Tlačové 3MF / farebné zostavy 3MF | 33 / 3 |
| STL / OBJ / STEP | 33 / 33 / 29 |
| PNG z opätovne načítaných sietí | 183 |
| Technické reporty / koncepty SK + EN | 30 / 30 |
| Skóre min. / medián / max. | 88,72 / 96,77 / 100 |
| Odhad tlače všetkých podložiek | 74 855 s, približne 20 h 48 min |
| Odhad celkového filamentu | 530,01 g |
| Z toho vypočítané podpery | približne 3,91 g |
| Súčet vrstiev podložiek | 4 936 |
| Dva procesy, čas celej dávky | 159,85 s |
| Overenie cache pri druhom spustení | 30 zásahov, 0,188 s |

Čas výroby súborov a odhad času na tlačiarni sú rôzne veličiny. Hodnoty nezahŕňajú ručné výmeny dielov a následnú montáž. Časy spracovania z jedného behu nie sú zárukou priepustnosti inde. Počas časti merania zdieľal stroj výkon s testami. [Podrobnosti každého modelu](models.csv) · [Dávka](batch.json) · [Cache](cache.json) · [Import zostáv](assembly-import.json)

## Zdroj, architektúra a zmeny

Základom je verejný strom [Nebula50/3D-Modeling-Thinker](https://github.com/Nebula50/3D-Modeling-Thinker) na revízii 6b625d99d9e9d08a6259517f2cfeac3670cb9478, zhodný s tagom v0.20.1. Lokálny pracovný priestor pôvodne nemal checkout. Repozitár používa adresáre vydaní, distribuované archívy, dvojicu manifestov, lokálny marketplace, štyri zručnosti a uložené verifikačné záznamy. Historické vydania zostali zachované. Verzia 0.21.0 pokračuje v strome 0.20.1. Z nainštalovaných pokynov 0.20.2 preberá aj rozšírený fotografický spúšťač.

Pôvodné CAD operácie vytvárajú a spätne načítavajú STEP cez CadQuery a OpenCascade. RECON3D obsahuje odhad pózy, kalibráciu, stereo, zväzkové vyrovnanie, vizuálny obal, TSDF, NURBS, optimalizáciu projekcie, segmentáciu, delenie objektov, zálohovanie stavu a export. Výpočtové jadro stojí na NumPy a SciPy. Voliteľné moduly pridávajú fotogrametriu, ONNX, PyTorch, Open3D, Manifold, Blender a lib3mf. Pôvodný kontrolný postup nemal jednotný front, reálne slicovanie P1S ani automatické koncepty na kontrolu.

Nová vrstva production používa priamo CAD a RECON3D, cez vlastné adaptéry ich dopĺňa o recepty, implicitné plochy, extrúzie profilov, 3D kontrolu s CGAL, meranie hrúbky lúčmi, profily Bambu, CPU rendery Embree, hodnotenie a obnoviteľný front. Zmeny jadra sa týkajú kompatibility kolíkov a DirectML. Pribudla nová sada kontrolných súčtov fotografického jadra. Podrobnosti sú v [CHANGELOG](../../CHANGELOG.md) a v [návode](../../v0.21.0/skills/parametric-3d-modeling/references/p1s.md).

## Porovnanie s 0.20.1

| Meranie v rovnakom prostredí | 0.20.1 | 0.21.0 |
|---|---:|---:|
| Spoločné parametrické úlohy s overením STEP | 54 / 54 | 54 / 54 |
| Vytvorenie, zápis a kontrola 54 STEP | 0,927 s | 0,979 s |
| Špička RSS pri CAD skúške | 359,9 MiB | 359,5 MiB |
| Najväčšia relatívna odchýlka objemu v CAD skúške | 5,12 × 10⁻¹³ alebo menej | 5,12 × 10⁻¹³ alebo menej |
| Uzavretá sieť na vstupe do kontroly | 33 / 33 | 33 / 33 |
| Export dielov do 3MF na rovnakom vstupe | 27 / 33 | 33 / 33 |
| Reálne slicovanie P1S v danom postupe | nebolo integrované | 33 / 33 |
| Špička RSS procesu pri spracovaní sietí | 587,8 MiB | 672,8 MiB |
| Testy so všetkými voliteľnými vstupmi | 104 / 105 | 125 / 125 |

Spoločná CAD skúška v čerstvom interpreteri vykonala všetkých 18 pôvodných operácií v mierkach 0,5, 1 a 2. Rozdiel času 0,052 s z jedného páru behov nepreukazuje zrýchlenie. Test zmeral rovnaké odchýlky obálky aj objemu. Test kolíkov v pôvodnom plugine zlyhal pre zmenu argumentu circular_segments v Manifold 4. Nová verzia používa kompatibilné pozičné argumenty. Jediné varovanie novej sady pochádza zo zásuvného modulu AnyIO pre pytest.

Na porovnanie sietí dostal pôvodný workflow._export rovnaké nezaokrúhlené sieťové diely vytvorené novými receptami. Pôvodný export s jedným náhľadom trval súhrnne 57,16 s. Nová dávka vytvorila geometriu v súčte za 26,34 s, kontroly a exporty zabrali 40,98 s, slicovanie 152,10 s a rendery 94,19 s. Ide o súčty časov v dvoch súbežných procesoch. Odlišný počet kontrol, výstupov, rendererov a súbežnosť bránia priamemu porovnaniu celkového času. RSS pri spracovaní sietí je maximum jedného procesu, bez súčtu pracovníkov a externého slicera. Nová verzia meria špičku každého pracovníka od štartu.

Open3D 0.20 označilo 253 párov trojuholníkov ako prieniky v šiestich dieloch. CGAL ich nepotvrdil. Nezávislý prepočet našiel pri každom páre oddeľujúcu os s kladnou medzerou. Najmenšia bola približne 0,0000124 mm. Zlepšilo sa rozhodovanie o exporte. Z toho nevyplýva zlepšenie samotného tvaru vstupných sietí.

[CAD merania](cad-comparison.json) · [Pôvodná kontrola](legacy.json) · [Overenie sporných párov](intersection-check.json) · [Pôvodné testy](legacy-tests.txt) · [Nové testy](tests.txt)

## Konkrétne opravy a optimalizácia

* Samostatné systémové JSON profily Bambu sa v prvom pokuse načítali bez predkov. Výsledkom bol neplatný profil s 200 mm podložkou a 0 g. Rekurzívne načítanie inherits a include a kontrola nastavení G-code bránia prijatiu takého výsledku.
* Pôvodný pokus zo série 30 zlyhal pri jednej spätnej kontrole objemu lampáša. Adaptívna Gaussova integrácia v jadre OpenCascade odstránila rozdiel pri zložito orezaných valcových plochách. Zostal limit 10⁻⁶.
* Nová poloha zadnej roviny stojana na štetce umožnila tlač na boku. Pri PLA 0,16 mm sa čas zmenil z 89,5 na 62,4 min, celková hmotnosť z 33,49 na 27,90 g a výpočet podpier zo 6,90 na 1,85 g. Zošikmený horný okraj lampáša znížil vypočítané podpery zo 4,88 g na 0 g.
* Kontrola hrúbky zachytila zúženie špičiek háčika. Po zmene výrezu je najmenšia nameraná vzorka 2,62 mm. Pri viečku, cievke a odznaku sa overila radiálna vôľa približne 0,25 mm a v CAD nulový prienik. Vzorkovanie nezaručuje pevnosť ani globálne minimum.
* Fotografia šálky zo scikit-image prešla segmentáciou SAM a lokálnym odhadom hĺbky Depth Anything V2 Small na CPU. Výstupom bol zámerne reliéf. Na samostatnom referenčnom renderi BMW z repozitára dosiahlo SAM s rámikom IoU 0,99558 voči model-mask.png, algoritmus podľa okrajov 0,11653 a automatický postup 0,11924. Toto porovnanie jednej siluety so zadaným rámikom nie je dôkazom presnosti hĺbky.
* Z inštalácie v dočasnom profile Codex CLI sa vykonalo šesť ďalších celých úloh. Išlo o rastrový profil, DXF, parametrický CAD, dvojkolíkové rozdelenie, fotografický reliéf a vizuálny obal z troch syntetických kalibrovaných pohľadov. Obálka 32 × 24 × 20 mm zodpovedala rozmerom syntetického vstupu. Stereo test použil skutočné snímky Aloe. Nešlo o rekonštrukciu ľubovoľného objektu z nekalibrovaných fotografií.

[Úpravy podpier](optimization.json) · [Inštalácia](installation.txt) · [Offline štart ZIP](zip-smoke.json) · [Segmentácia](segmentation.json) · [Ďalšie skúšky](extra-details.json) · [Verzie závislostí](versions.txt)

## Reprodukcia a obmedzenia

Testy prebehli v Debian 13, CPython 3.12.14 v prostredí s kvótou dvoch CPU a 8 GiB RAM. Bambu Studio bolo spustené z oficiálneho ubuntu24.04 AppImage s knižnicami WebKitGTK dostupnými lokálne. Výrobný postup podporuje CPU. Xeon E5-2690 v4, RX 580, CUDA, DirectML, Fusion a fyzická P1S neboli k dispozícii na hardvérovú skúšku. Na vzorky počas tejto práce sa použili prevažne lokálne generované tvary. Bez skutočného merania nemožno potvrdiť mechanické zaťaženie ani presnosť výtlačkov.

Z koreňa repozitára po inštalácii závislostí a nastavení BAMBU_STUDIO a BBL_PROFILES spusti nasledujúce príkazy. Pre úplnú sadu treba aj pytest, open3d-cpu, opencv-python-headless a voliteľné dáta. RECON3D_ONNX_MODELS musí odkazovať na priečinok s váhami SAM a Depth Anything. RECON3D_REAL_STEREO má obsahovať aloeL.jpg a aloeR.jpg z opencv/opencv, vetva 4.x, samples/data. Test kontroluje ich SHA-256.

```bash
python verification/p1s/cad-comparison.py
cd v0.21.0/skills/parametric-3d-modeling
export PYTHONPATH=scripts
python -m pytest -p no:cacheprovider -rs
python -m production.benchmark ../../../verification/p1s ../../../v0.20.1/skills/parametric-3d-modeling
python -m production.crosscheck ../../../verification/p1s
python -m production examples/p1s-30.json ./spool --workers 2
python ../../../verification/p1s/collect.py ./spool ./models.zip
```

Aktuálne stránky pravidiel MakerWorld a wiki Bambu v tomto prostredí vracali HTTP 402. Súlad s aktuálnym znením a exkluzívnym programom preto nie je potvrdený. Koncepty nechávajú licenciu otvorenú, uvádzajú AI a žiadajú kontrolu práv, skutočných fotografií, nastavení a funkcie. Zverejnenie aj rozhodnutie o exkluzivite ostávajú na používateľovi.
