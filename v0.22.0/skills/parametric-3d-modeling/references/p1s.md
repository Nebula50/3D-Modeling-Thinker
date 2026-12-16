# Výrobný režim 0.22.0

[Jemnosť povrchu, vlastný STEP, detail a ochrana pred deformáciami](surfaces.md)

## Spustenie

Rozbaľ dôveryhodný ZIP. V adresári `skills/parametric-3d-modeling` použi Python 3.12 na Linuxe x86_64. Balík obsahuje pôvodné váhy SAM a offline runtime pre fotografický spúšťač. Výrobný režim potrebuje navyše knižnice z requirements-p1s.txt a samostatne nainštalované [Bambu Studio](https://github.com/bambulab/BambuStudio/releases). Použi CLI a profily z tej istej verzie. Cesty nastav podľa inštalácie.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-p1s.txt
export BAMBU_STUDIO="/opt/BambuStudio/bin/bambu-studio"
export BBL_PROFILES="/opt/BambuStudio/resources/profiles/BBL"
"$BAMBU_STUDIO" --help
python -m production examples/p1s-30.json ./spool --workers 2
```

Ak je program dostupný cez PATH pod názvom bambu-studio, prvá premenná je voliteľná. Pri AppImage použi spustiteľný súbor a cestu k rozbaleným profilom BBL. Profilový adresár musí obsahovať `machine`, `filament` a `process`. Kód používa schému overenú na Bambu Studio 02.09.02.65. Odlišné verzie môžu vyžadovať prispôsobenie názvov profilov a metadát. Pri nezhode kontrola zlyhá.

## Vstupný zoznam

JSON obsahuje 1 až 30 samostatných objektov. Cesty k súborom sa vyhodnocujú vzhľadom na manifest. Pre vlastnú zákazku vytvor vlastný manifest a prispôsob cesty. ID musí byť jedinečné, dlhé 1 až 63 znakov, z latinských písmen bez diakritiky, číslic, podčiarkovníka alebo spojovníka a začínať alfanumericky.

```json
[
  {"id":"adapter","prompt":"Vytvor montážna príruba diameter=72mm bore=10","material":"PETG","layer":0.20},
  {"id":"spool","design":"bobbin","parameters":{"clearance":0.3},"colors":["#346680","#EB9748"]},
  {"id":"boss","cad":"bracket-operations.json","expected_mm":{"x":38,"y":24,"z":14}}
]
```

Zvoľ jeden z nasledujúcich typov. Rozmery sú v mm. Hodnota `expected_mm` kontroluje zadané osi obálky jedného dielu v zdrojovom systéme s odchýlkou do 0,001 mm. Zaokrúhlenie siete môže byť väčšie ako táto tolerancia. Pri tesnom meraní používaj nominálne rozmery a STEP v pôvodnom CAD zadaní.

* `prompt` alebo `design` vyberá konštrukciu z [katalógu](../production/catalog.tsv). Funguje ID, slovenský názov aj anglická časť názvu za bodkou •. Predpona môže byť napríklad „Vytvor“ alebo „Make a“. Na koniec patria voliteľné páry parameter=hodnota. Neznámy opis alebo parameter skončí chybou. Pri voľnom texte mimo katalógu má agent vypracovať vlastný plán, vytvoriť geometriu podľa zadania a odovzdať ju cez cad alebo mesh.
* `step` načíta jeden platný objemový diel STEP.
* `cad` je cesta k pôvodnému JSON pre [CAD operácie](../examples/bracket-operations.json). Použi jeden finálny uzavretý solid. `mesh` prijíma jednu metrickú sieť cez RECON3D, napríklad STL, triangulovaný OBJ, 3MF alebo NPZ. STL a OBJ sa interpretujú v mm. Voľba `"split":"dowels"` pri mesh delí uprostred najdlhšej osi. Vyhľadá dva kolíky Ø4 s radiálnou vôľou 0,25 a ochrannou stenou 1,2. Vyžaduje súvislý materiál na oboch stranách. Výstup má štyri diely. Pri vlastných farbách zadaj práve jednu hodnotu #RRGGBB na diel.
* `drawing` podporuje čistý 2D DXF v mm s uzavretými profilmi a `parameters.height_mm`. Pre čiernu vyplnenú siluetu na bielom PNG zadaj aj `width_mm`. Odstráň kóty, text a pomocné čiary. Raster sa kontúruje s toleranciou 0,65 pixelu. Viacpohľadové kótované výkresy treba previesť do parametrov CAD, OCR nie je súčasťou spracovania.
* `photo` vytvára výlučne výslovne zvolený reliéf s rovnou zadnou stranou. Zadaj `"parameters":{"mode":"relief","width_mm":78,"rise_mm":7,"box":[125,18,425,318],"depth_model":"models/depth-anything-v2-small.onnx"}`. Súradnice rámika v pixeloch sú xmin, ymin, xmax, ymax po orientácii podľa EXIF. Priložený SAM 2.1 Tiny použije rámik. Alternatívou je `mask` s bielym popredím alebo automatická segmentácia podľa okraja obrázka. `fill_holes:true` iba pri súvislom plnom objekte. Skontroluj overlay a mapu relatívnej inverznej hĺbky. Zadná strana a výška reliéfu sú návrhové voľby. Monokulárna hĺbka nedokazuje metrický tvar.
* `views` je pole najviac 16 záznamov s `photo`, voliteľnou `mask` alebo `box`, voliteľnou axiálnou hĺbkou `depth` ako NPY v mm a kamerou `camera` podľa [RECON3D](recon3d.md). Použi K, R, t, size a prípadne ortho v spoločnej metrickej sústave. V parameters zadaj `bounds_mm` ako dva rohy a `resolution` od 12 do 128. Vykoná sa prienik siluet a prípadne fúzia TSDF. Prienik siluet nedokáže odvodiť neviditeľné preliačiny. Orezanie objemu hranicou je chyba.
* `recon` je cesta k existujúcemu projektu RECON3D vrátane kalibrácie, meraní, stereo alebo lokálnej korekcie. Vyžaduje metrickú mierku. Používa pôvodný run_job a jeho pravidlá. Pri nejednoznačných pohľadoch dodaj kameru, mierku alebo vlastný základ tvaru.

Depth Anything nie je pribalený. Voliteľné získanie váh so súhlasom so sieťovým prenosom spustíš cez `PYTHONPATH=scripts python -c "from recon3d.photo_models import fetch_models; fetch_models('models')"`. Overuje SHA-256, sťahuje aj SAM. Výrobný režim nič nesťahuje. Inference skúša dostupné CUDA alebo DirectML a potom CPU. Na RX 580 s bežným Linuxom počítaj s CPU. Windows s DirectML nebol testovaný. Nespúšťaj súčasne rôzne distribúcie ONNX Runtime v jednom prostredí.

### Rozsahy parametrov

| Návrh | Rozsah v mm |
|---|---|
| cable-comb, funnel | slot 3–7, throat 10–22 |
| desk-tray, phone-rest | width 85–180, gap 11–20 |
| coupler, pulley | bore 5–12, diameter 32–75 |
| tin, bobbin, flower | clearance 0,18–0,40 na stranu, tin aj diameter 40–90 |
| focus-mask, dust-cap, cup-liner | diameter 74–130, 24–120, 50–95 v uvedenom poradí |
| flange | diameter 50–120, bore 6–22 |
| gusset, radius-gauge | width 42–90, step 1–2,5 |

Ostatné recepty majú pevné rozmery. Každú zmenu parametrov treba znovu overiť. Ochrana duplicít v tom istom výstupnom priečinku blokuje druhý model z rovnakej rodiny. Revízie uchovávaj ako revízie jedného návrhu.

## Kontroly a výsledky

1. RECON3D kontroluje hrany, orientáciu a objem. Trimesh kontroluje samostatné komponenty a duplicity. Graf rohov trojuholníkov kontroluje spojitosť okolia vrcholu. CGAL hľadá prieniky v platnej polyedrickej sieti. Pri chybe nasleduje zlúčenie vrcholov na 7 desatinných miest, odstránenie opakovaných a degenerovaných plôch, orientácia normál a uzavretie malých konvexných rovinných dier do 0,8 mm. Opakovaná neúspešná kontrola vyradí diel. Zámerné tenké prvky sa svojvoľne nezväčšujú.
2. Hrúbku preveruje 2 048 vzoriek podľa plochy a najviac 30 000 ťažísk trojuholníkov. Lúče dopadajú na protiľahlé plochy s kosínusom nad 0,55. Vyžaduje sa aspoň 97 % zásahov a minimum 0,8 mm s toleranciou 0,001. Pod 1,2 mm sa zaznamenáva riziko krehkosti. Ide o vzorkovanie, bez záruky globálneho minima alebo pevnosti.
3. Šesť smerov porovnáva previsy nad 45°, výšku a styk s podložkou. Projekcia ťažiska musí ležať v konvexnom obale kontaktu s rezervou aspoň max(0,5 mm, 2,5 % výšky). Kontakt musí mať aspoň max(4, 0,4 × výška v mm) mm². Kód minimalizuje podiel previsov + 0,025 × pomerná výška − 0,035 × podiel styku. Skutočná priľnavosť závisí od povrchu.
4. Výstupom na tlač je **model.3mf v priečinku každého dielu**. Obsahuje orientovanú geometriu, bez G-code. Bambu Studio načíta priamo tento súbor. Overujú sa rozmery importu do 0,01 mm, počet častí, manifold, počet trojuholníkov a nastavenia v skutočnom G-code. Použi profil z reportu pri opätovnom slicovaní. Nominálny objem P1S je 256³ mm, konkrétny profil môže vylučovať roh 18 × 28 mm a obmedziť Z na 250 mm. Limity výrobcu sa neobchádzajú.
5. Materiál PLA Basic alebo PETG HF, tryska 0,4, vrstvy 0,12 / 0,16 / 0,20, 3 steny, výplň 15 %, automatické podpery. Každý diel má samostatnú podložku, farbu meníš ručne. Čas je total_predication z result.json. Gramy a vrstvy pochádzajú z hlavičky G-code. Hmotnosť podpier je prepočet kladných relatívnych E pri pohyboch v sekciách Support vrátane rozhrania, s hustotou profilu a priemerom 1,75 mm. Nezahŕňa osobitné čistenie trysky. Súčet vrstiev je za všetky podložky. Pracovný G-code sa neodovzdáva.
6. STL a OBJ sú v tlačovej polohe, STEP je v súradniciach zostavy tam, kde existuje analytický solid. Pri prenose STEP sa kontroluje platnosť, objem s relatívnou toleranciou 10⁻⁶ a obálka do 0,001 mm. Pri triangulácii je samostatný limit obálky 0,001 mm a zmeny objemu 0,1 %. Lokálne odchýlky sa merajú podľa [profilu povrchu](surfaces.md). Farebný assembly.3mf slúži ako pohľad na zložený model. Overuje sa cez lib3mf. PNG vznikajú z opätovne načítaných tlačových 3MF po spätnom prenose do polohy zostavy. Záber detailu sa vyberá podľa exponovaných hrán. Skontroluj jeho vecnú relevanciu.

### Skóre

Súčet piatich položiek je technická heuristika. Značka clamp(x) znamená obmedzenie na interval 0 až 1. Pri viacerých dieloch sa zohľadňuje najhorší podiel geometrického rizika.

* Geometria 25 bodov až po úspešnej validácii a spätnom načítaní. Neplatný model sa ďalej nehodnotí.
* Tlačiteľnosť 5 × clamp(rezerva ťažiska / (0,1 × výška)), 5 × clamp(1 − 4 × podiel previsov), 5 × clamp(1 − 20 × podiel krehkých zásahov) a 10 bodov za reálne slicovanie. Pri varovaní slicera sa odpočítajú 4.
* Vizuálna kvalita 8 × podiel neorezaných celkových pohľadov, 6 × clamp(pokrytie perspektívy / 0,24), 6 × clamp(najvyššia smerodajná odchýlka jasu objektu / 30). Táto metrika meria čitateľnosť renderov. Umeleckú hodnotu posudzuje človek.
* Originalita 15 × clamp(najmenšia vzdialenosť / 0,30). Porovnávajú sa počty dielov, Eulerova charakteristika, podiel objemu, plocha delená objemom na 2/3 a hlavné momenty zotrvačnosti delené objemom na 5/3. Vzdialenosť je maximum relatívnych rozdielov. Rozdielna topológia alebo počet dielov má vzdialenosť 1. Referencie sú sedem základných telies a dokončené modely v danom priečinku v čase kontroly. Pod 0,03 alebo pri rovnakom recepte sa nový návrh vyradí. Podobnosť môže mať falošné zhody aj prehliadnuté prípady. Výsledok závisí od poradia. Neoveruje autorské práva ani ponuku MakerWorld.
* Efektivita 5 × clamp(1 − 3 × hmotnostný podiel podpier), 5 × clamp(24 / priemerné sekundy na vrstvu), 5 × clamp(0,75 × objem v cm³ / gramy filamentu). Bez slicovania 0 bodov.

Pri skóre pod 85 alebo chybe slicovania sa skúša výplň 12 %, vrstva 0,20 pri nezadanej výške a potom druhá stabilná orientácia. Najlepší prípustný výsledok sa zachová. Skóre pod 85 po pokusoch znamená failed. Pri chýbajúcom sliceri sa kontrola označí not_run s neznámymi metrikami, kód vráti unverified a nevytvorí publikačný koncept.

## Prevádzka a kontrola pred publikovaním

Opakuj ten istý príkaz po prerušení. Front v queue.json používa UTC a limit 30 rôznych ID denne v jednom pracovnom adresári. Zámky chránia súbežné zápisy. Dokončené úlohy prejdú kontrolou hashov, prerušená úloha sa obnoví od začiatku. Zmenené výsledky sa archivujú v .history. RECON3D projekty sa spúšťajú znovu pre závislosti mimo manifestu. Pri zmene nainštalovaných knižníc alebo runtime obnov cache. Nezdieľaj súkromné zdroje, lokálne cesty a diagnostické dáta vo verejnom profile.

Predvolený počet procesov rešpektuje limity CPU a RAM s rozpočtom 2,25 GiB na proces a stropom 4. Na Xeone E5-2690 v4 so 16 GB začni s 2 procesmi pri obrázkoch a 3 až 4 pri CAD. Sleduj reálnu pamäť a ovládač. Rozpočet je heuristika. Pre veľké projekty použi --workers 1.

Iba stav review má makerworld-draft.md. Doplň sources, license a pri vlastnom vstupe title, category, en, sk. Over popis, funkciu, reálny výtlačok, tolerancie, fotografie, pôvod, ochranné známky, použitie AI a aktuálne podmienky priamo na [MakerWorld](https://makerworld.com/). Bez samostatného overenia neprihlasuj model do exkluzívneho programu. Nevydávaj render za fotografiu výtlačku. Program nemá publikačné rozhranie. Návrhy do auta sú iba pre stojace vozidlo a vyžadujú skúšku teplotnej odolnosti. Astronomické doplnky neslúžia na pozorovanie Slnka.
