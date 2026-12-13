# Digitálny cieľ 0,001 mm

Pri rozmerovom modelovaní a exporte používaj predvolenú absolútnu toleranciu **0,001 mm**. Znamená najväčšiu prípustnú odchýlku pri konkrétnom overenom rozmere, napríklad rozmer 20,000 mm s intervalom 19,999–20,001 mm. Súradnice a medzivýsledky uchovávaj v plnej dostupnej presnosti. Hodnoty zobrazené na tri desatinné miesta používaj ako formát zápisu. V reportoch ponechaj dostatok číslic na porovnanie s toleranciou.

## Parametrické diely a formáty

- Modeluj z menovitých rozmerov. Pri otvoroch, dosadacích plochách a vôľach over príslušný prvok aj po opätovnom otvorení zdrojovej geometrie alebo exportu. Pri STEP môže CAD projekt obsahovať napríklad `"expected_dimensions_mm": {"x": 20.001, "z": 4.500}`. Kontrolujú sa zadané rozmery obálky. Report uvádza aj maximálnu toleranciu CAD entít a odchýlku obálky pri prenose.
- Pre analytické tvary a kritické plochy ponechaj STEP, ak ho pracovný postup dokáže použiť. Pre tlač zvoľ nastavenie triangulácie podľa dovolenej povrchovej odchýlky. Pri kružnici s polomerom `r` a povolenou odchýlkou `e` môžeš pre `0 < e < r` odhadnúť počet segmentov pomocou `ceil(pi / (2 * asin(sqrt(e / (2*r)))))`, najmenej tri. `e` zvoľ podľa zvyšného rozpočtu chyby po započítaní tolerancie jadra a exportu. Výsledný oblúk alebo krivku reálne premeraj.
- Pre binárny STL použi `scripts/stl_precision.py --max-coordinate-mm MAX_ABS --min-feature-mm FEATURE --tolerance-mm 0.001`. Float32 rozlíšenie sa zhoršuje s veľkosťou súradníc. Pri farebnom 3MF z dodaných STL kontrola porovná prenesené vrcholy a rozmery s načítaným STL. Na chybu pred vznikom vstupného STL je potrebný pôvodný CAD model alebo nezávislé rozmery.
- Pri odlišnej tolerancii nastav `precision_mm` v CAD alebo RECON3D JSON-e. Exportér farebného 3MF má voľbu `--precision-mm`.

## Rekonštrukcia a fyzický originál

Výstupný rozmer nastavený cez `size_mm` sa overuje po znovunačítaní digitálneho súboru. Dokumentuje mierku modelu. Presnosť tvaru voči originálu potrebuje oddelené metrické referencie, kalibráciu a známu neistotu.

V RECON3D môžeš pridať napríklad `"depth": {"array":"depth.npy","measured":true,"uncertainty_mm":0.0003}` v scéne s `"scene_units":"mm"`. Neistota má pokryť tú časť rozpočtu chyby, ktorá vznikla meraním, kalibráciou a zarovnaním. Pri úprave potvrdzuj iba pozorované vzorky. Report uvádza maximálnu a RMS axiálnu odchýlku, počet porovnaných pixelov a rozstup vzorkovania v pracovnom obraze. Geometria medzi vzorkami, neviditeľné časti a neskoršie tlačové opravy potrebujú vlastné overenie.

Presnosť vytlačeného dielu závisí od zariadenia, materiálu, orientácie a ďalšieho spracovania. Odchýlku hotového dielu potvrdí až jeho meranie.
