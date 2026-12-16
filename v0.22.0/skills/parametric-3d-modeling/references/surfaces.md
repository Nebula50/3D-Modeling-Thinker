# Jemnosť povrchov pri prvom exporte

Pre generátor je predvolená kvalita `fine`. Pri detailoch na veľké priblíženie použi `macro`. Zmena kvality patrí k zdroju modelu. Počet trojuholníkov sám o sebe nevypovedá o chybe tvaru.

## Vlastný model

Použi [výrobné prostredie](p1s.md) a jeden objemový diel v STEP. Nasledujúci súbor ulož ako `jobs.json` vedľa `diel.step`.

```json
[
  {"id":"diel","step":"diel.step","quality":"macro"}
]
```

```bash
python -m production jobs.json vysledky --workers 1
```

Pri požadovanom detaile pridaj do zadania napríklad `"detail":{"center_mm":[12,8,2],"width_mm":6}`. Stred je v pôvodných súradniciach zostavy. Záber pokrýva uvedenú šírku v rovine prechádzajúcej stredom kolmo na pohľad. Smer kamery zostáva predvolený. Odkrytú plochu skontroluj na obrázku. Rovnaké nastavenie platí aj pre katalógové a viacdielne modely.

K príkladu podľa rozmerov iPhonu 14 Pro patrí [parametrický skript](../examples/phone_fidelity.py). Vytvorí vlastnú študijnú maketu a vstup pre generátor. Rozmery vychádzajú z [výkresu Apple](https://developer.apple.com/download/files/accessories/dimensional-drawings/iphone-14-pro.pdf). Prechody medzi plochami, drážka na prednej strane, hĺbky otvorov a vnútorné stupne optiky sú odvodené. Predná strana leží na podložke. Ide o súkromnú skúšku geometrie bez overenia montáže alebo oprávnenia na zverejnenie.

```bash
python examples/phone_fidelity.py pokus
python -m production pokus/jobs.json pokus/vysledky --workers 1
```

## Čo sa meria

| Kontrola CAD | fine | macro |
|---|---:|---:|
| Limit chyby na vzorkách zakrivených plôch | 0,004 mm | 0,0015 mm |
| Počiatočný parameter priehybu hrany | 0,0009 mm | 0,00045 mm |
| Počiatočný uhol v radiánoch | 0,038 | 0,023 |
| Limit odchýlky obálky a jej rozmerov | 0,001 mm | 0,001 mm |
| Limit relatívnej zmeny objemu | 0,1 % | 0,1 % |

* Výpočty začínajú od kópie CAD bez starej triangulácie. Pri toroidných prechodoch sa začína uhlom 0,060 alebo 0,035 rad. Znižuje to zbytočné delenie v dvoch smeroch. Limity prijatia zostávajú rovnaké.
* Na nepravidelných vytiahnutých, Bézierových a B-spline plochách sa podľa odchýlky delia vnútorné hrany spolu s oboma susednými trojuholníkmi. Okraje medzi CAD plochami spravuje OpenCASCADE. Lokálne delenie potrebuje dostupnú neperiodickú UV parametrizáciu.
* Merajú sa stredy hrán a ťažiská trojuholníkov proti nosnej ploche. Na valcoch, kužeľoch, sférach a torusoch sa meria každý trojuholník. Na ostatných zakrivených plochách sa projektuje najviac 96 trojuholníkov na plochu, pri vytiahnutí až 2 048. Roviny sa vynechávajú. Ide o vzorkovanie. Maximálna chyba medzi vzorkami, presnosť skutočného predmetu a výrobné odchýlky zostávajú neznáme.
* Pri prekročení limitu nasleduje nový výpočet z CAD s prísnejšími nastaveniami. Po troch neúspešných pokusoch sa úloha zamietne. Ak by spracovanie dielu prekročilo 420 000 trojuholníkov, úloha sa zastaví. Rozdeľ zložitú zostavu na skutočné diely. Kontroluj `parts[].fidelity.attempts` a `parts[].fidelity.surfaces`.
* Prenos 3MF sa kontroluje presnou zhodou vrcholov a indexov po načítaní. Pri STL a OBJ sa meria posun každého rohu každého trojuholníka do 0,00005 mm v tlačovej polohe. Normály v OBJ a náhľadoch sú vážené uhlami. Pokiaľ susedné steny zvierajú zmenu smeru 20° alebo viac, ich normály ostávajú oddelené. Spracovanie nemení polohu vrcholov. Iné prehliadače môžu normály prepočítať.
* `scripts/audit_geometry.py export-stl` používa rovnakú trianguláciu v kvalite fine a vlastnú kontrolu exportu. Pre OpenSCAD použi `use <examples/surface_quality.scad>` so správnou relatívnou cestou a `smooth_cylinder(r=7.805,h=4.18);`. Pri zložitejších telesách použi `surface_fn(r)` na jednotlivé kruhové prvky. Zámerné plôšky, závity a ozubenie vyžadujú samostatnú kontrolu.
* Správa o rozmeroch nenahrádza kontrolu dosadania. Pred finálnym odovzdaním prezri celý výrobok aj detail. Pri funkčných rozmeroch zmeraj otvor, vôľu a povrch oproti podkladu aj po otvorení exportu.

## Ostatné vstupy

* Pre implicitné zvieratá je krok mriežky 0,40 alebo 0,30 mm. Skrutkovito zvlnená nádoba používa 384 × 96 alebo 576 × 144 vzoriek na stenu. Reliéf má najviac 240 alebo 360 stĺpcov podľa podkladu. Predvolená hustota kalibrovanej objemovej rekonštrukcie je 84 alebo 112 na najdlhšej osi. Pri explicitnej hodnote `resolution` rozhoduje zadanie.
* RECON3D pri paneloch automaticky spresňuje mriežku odvodenú z povrchu. Výstup `mesh-uv.npz` uchováva osi mriežky. Sleduj `tessellation.sampled_tolerance_met` a pri nesplnení označ výsledok ako neoverený. Použi vlastný `mesh_chord_tolerance` na zmenu cieľa. Pre 2D siluety, už triangulované siete a existujúce projekty platí rozlíšenie podkladu. Na úpravu hrubého valca alebo diery je najspoľahlivejší pôvodný CAD.
* Pre zašumenú organickú sieť v mm je možné výslovne nastaviť napríklad `{"id":"sken","mesh":"sken.stl","denoise_mm":0.03}`. Najväčší dovolený posun je 0,1 mm. Funkcia sa nepoužíva pri automatickom delení ani pre CAD. Zamkne hrany od 24° a vrcholy na medziach obálky. Skúša korekciu pozdĺž normály a ponechá ju pri poklese lokálnej nerovnosti aspoň o 2 %, zmene objemu do 0,1 %, zachovaní orientácie stien a úspešnej kontrole topológie a hrúbky. V opačnom prípade ostane pôvodný povrch. Výsledok `fidelity.accepted` vyjadruje prijatie korekcie. Filtrácia môže odstrániť aj skutočnú textúru, preto ju na technických dieloch nepoužívaj.
