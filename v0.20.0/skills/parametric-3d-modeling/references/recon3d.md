# Rekonštrukcia z fotografií v 3D Modeling Thinker

RECON3D je súčasťou skillu `parametric-3d-modeling`. Na CPU potrebuje Python 3.10+, NumPy a SciPy. Pillow načítava JPEG/PNG. Alternatívou sú polia `.npy` a interný zápis PNG. OpenCV môže použiť SIFT a GrabCut. Voliteľné závislosti pre jednotlivé operácie sú `manifold3d` (delenie a kolíky), `open3d` (Poisson a kontrola siete) a `onnxruntime` (vlastné modely hĺbky a segmentácie). Zásuvka samotná neobsahuje váhy ONNX.

## Od fotografií k modelu

Z priečinka `skills/parametric-3d-modeling` spusti:

```bash
PYTHONPATH=scripts python -m recon3d analyze fotka-1.jpg analyza-1
PYTHONPATH=scripts python -m recon3d run projekt.json vysledok-01
PYTHONPATH=scripts python -m recon3d template              # úplná šablóna úlohy
PYTHONPATH=scripts python -m recon3d validate projekt.json # kontrola pred behom
PYTHONPATH=scripts python -m recon3d summary vysledok-01   # súhrn report.json
```

Minimálny projekt s dvoma dostatočne sa prekrývajúcimi zábermi:

```json
{
  "views": [
    {"photo": "fotka-1.jpg"},
    {"photo": "fotka-2.jpg"}
  ],
  "size_mm": 160,
  "colors": 3
}
```

V tomto režime sa pohľady odhadujú z párov obrázkových bodov. Predvolený horizontálny uhol záberu je 55°. Výsledné miery sú relatívne a `size_mm` nastaví najväčší rozmer exportu. Na dosiahnutie absolútnej mierky použi známu vzdialenosť kamier v `matches.baseline` s `scene_units: "mm"` alebo kamery kalibrované v milimetroch. Textúrované spoločné oblasti a odstup kamier pomáhajú určeniu hĺbky. Lesklé plochy, zakryté súčiastky alebo veľmi odlišné uhly často potrebujú masky a orientačné body. Automatická rekonštrukcia môže skončiť výzvou na kalibráciu alebo zadanie hraníc objemu.

### Presný vstup a úprava časti existujúceho modelu

| Nastavenie | Význam |
| --- | --- |
| `views[].mask` | Maska objektu v mierke a orientácii pôvodnej fotografie, hodnoty nad nulou označujú objekt. |
| `views[].K`, `views[].dist` | Kalibračná matica a voliteľné Brown–Conrady koeficienty `k1,k2,p1,p2[,k3]`. Pixely sa počítajú od rohu. Stred prvého pixela je `(0.5, 0.5)`. |
| `views[].camera` | Kamera registrovaná k svetovým súradniciam. Používa `K`, rotáciu `R`, posun `t`, voliteľne `ortho` a `dist`. Platí `x_camera = R @ x_world + t`. |
| `views[].landmarks` | Dvojice polí `world` a `pixels`. Použi najmenej šesť 3D bodov mimo jednej roviny alebo štyri body s počiatočnou kamerou. |
| `views[].surface_landmarks` | Body na vstupnej sieti a vo fotke, napríklad `[{"face":2,"bary":[0,0,1],"pixel":[83.5,46.5],"weight":1}]`. Tri barycentrické váhy určujú bod na trojuholníku v poradí jeho vrcholov. Pixel zadaj na pôvodnej fotografii. |
| `views[].confidence` | Sivá maska vo formáte 0–1 alebo 0–255. Nižšie hodnoty znižujú váhu odleskov a nespoľahlivej hĺbky. |
| `views[].parts` | Mapa `labels` vo formáte `.npy` alebo PNG s indexmi. `face_to_label` mapuje ID dielu modelu na ID v obrázku, napríklad `{"4": 9}`. |
| `views[].depth` | Kamera a hĺbka majú spoločnú mriežku. Použi `{"array":"depth.npy","scale":1,"offset":0}`. Kladná hodnota je súradnica Z kamery. `measured:true` označuje vstup, ktorý dodávateľ skutočne nameral v milimetroch. `uncertainty_mm` je voliteľná absolútna hranica neistoty merania vrátane zarovnania kamery. |
| `matches` | Voliteľné `pixels_a` a `pixels_b` v prvých dvoch fotkách alebo `baseline` pre známu mierku. Ďalšie automaticky registrované snímky potrebujú zdieľané body s prvou dvojicou. |
| `stereo` | Jedna konfigurácia alebo pole konfigurácií `{"views":[0,1],"disparities_px":[4,64],"window":9}`. Rozsah je v pracovných pixeloch po zmene veľkosti a rektifikácii. Každý ľavý pohľad môže mať jeden zdroj hĺbky. |
| `bounds` | `[[xmin,ymin,zmin],[xmax,ymax,zmax]]` vo svetových súradniciach. Potrebné, keď spoľahlivé hĺbky ani triangulované body rozsah neurčia. |
| `mesh` | Vstupný STL, statická geometria GLB cez Trimesh, triangulovaný OBJ, základný 3MF alebo NPZ. Pre korekciu existujúceho modelu dodaj kamery alebo orientačné body v súradniciach modelu. |
| `editable_parts`, `editable_vertices` | ID dielov alebo indexy upraviteľných vrcholov. Pri výbere dielov sa zdieľané vrcholy so zamknutými dielmi zamknú. |
| `assign_parts_from_photos`, `part_names` | Voliteľný prenos označených oblastí na vstupnú sieť. `part_names` mapuje ID dielov na ich názvy. |
| `iterations`, `time_budget_s`, `max_image_side`, `volume_resolution` | Ovládajú počet a čas iterácií, dlhšiu stranu pracovného obrázka a vzorkovanie objemu. Časový rozpočet sa kontroluje medzi iteráciami. |
| `soft_silhouette`, `measure_photo_reprojection` | Predvolene zapnutá diferenciácia pokrytia pozdĺž viditeľných hrán a meranie reprojekcie spoločných bodov pri podporovaných perspektívnych pohľadoch. |
| `precision_mm` | Absolútna digitálna tolerancia v milimetroch. Predvolená hodnota je 0,001. |
| `size_mm`, `scene_units`, `colors`, `palette` | Výstupná mierka, potvrdené jednotky scény, najviac 16 odtieňov a voliteľné explicitné HEX farby. Bez nastavenej mierky a potvrdených milimetrov vznikne NPZ a náhľad. |
| `printer` | `nozzle_mm`, `wall_mm`, `bed_mm`, `check_intersections`, voliteľné `close_holes_mm` pre malé rovinné otvory. |

Pri vstupnej sieti bez zoznamu upraviteľných dielov alebo vrcholov sa automaticky vyberajú časti s lokálnou odchýlkou. Prah je predvolene 2 pixely a mení sa cez `local_tolerance_px`. Zdieľané vrcholy mimo vybranej oblasti sa uzamknú. Pri hrubej sieti môže byť potrebné označiť diel ručne.

Projekt spracúva súbory relatívne k JSON-u. Surové fotografie sa najprv natočia podľa EXIF a analytické mapy musia zodpovedať tejto orientácii. Kamery a vstupné odchýlky zostávajú v pôvodnom súradnicovom systéme. Výstup `size_mm` presúva model do stredu a rovnomerne mení mierku. Ak zachovávaš registrované súradnice existujúceho modelu, potvrď `scene_units: "mm"` a vynechaj `size_mm`.

Pri vlastnej segmentačnej sieti zadaj `views[].parts.model` a `face_to_label`. Pri hĺbke z jednej fotky použi `views[].depth.model` a konverziu `scale`, `offset` a prípadne `inverse`. Adaptér spracúva RGB NCHW ONNX modely. Dynamické modely vyžadujú `inference.input_size` vo formáte šírka, výška a modelovo špecifické `mean`, `std` či `output_name`. Na jednu fotku bez počiatočnej siete treba hĺbku a použiteľnú kameru. Perspektíva zadnej strany zostane odhadom.

### Výstup a overenie

- `model.3mf` vznikne, keď má model potvrdené milimetre, uzavreté a konzistentne orientované hrany a kladný orientovaný objem. Modul ho po zápise znovu načíta. Keď sa vykoná kontrola samopriečnikov a nájde kolíziu, výstup zostáva v NPZ.
- `preview.png` používa trojuholníky z opätovne načítaného 3MF alebo NPZ. `model.npz` zachováva identitu dielov a pôvod každej plochy.
- Časť `precision` v reporte porovná znovu načítaný výstup s digitálnym modelom. Pri metrickej hĺbke uvádza aj chyby vzoriek a deklarovanú neistotu. [Podrobnosti o presnosti](dimensional-precision.md)
- `report.json` zaznamenáva pre každú iteráciu IoU siluety, chybu hranice, metriky dielov a siete, reprojekciu bodov viazaných na sieť, reprojekciu viditeľných spoločných obrazových bodov, chybu z dostupnej hĺbky, veľkosť zmeny vrcholov a čas. Chyba kalibrácie má samostatné pole. Chýbajúce pozorovanie sa v JSON zaznamená ako `null`.
- `view-XX-depth-error.npy` obsahuje podpísaný rozdiel medzi vyrenderovanou a referenčnou hĺbkou v jednotkách scény. Miesta bez porovnateľnej hĺbky majú hodnotu NaN. `face-evidence.npz` obsahuje aj RMS hĺbkovej odchýlky pre každú pozorovanú plochu. Posun vrcholov sa meria voči vstupnému modelu a vyjadruje rozsah úpravy.
- Na mapách `view-XX-errors.png` zelená vyjadruje prekrytie siluet, červená prebytok modelu, modrá chýbajúcu oblasť a žltá nezhodu dielu. `face-evidence.npz` zaznamenáva počet viditeľných pohľadov, ich uhlovú rozmanitosť a skóre dôvery. Skóre je heuristika založená na obrazovej podpore.
- Pôvod plochy má štyri hodnoty. `preserved` pochádza zo vstupného modelu, `reconstructed` stojí na fotkách alebo hĺbkovom odhade, `estimated` je odvodený objem, uzáver či nepozorované miesto a `measured` označuje podporu výslovne deklarovanou metrickou hĺbkou.

Pre tlač bez AMS zapni `printer.separate_parts` pri modeli, kde každá označená oblasť už tvorí uzavretý diel. `printer.split_for_bed: true` a `bed_mm` plánujú rozdelenie pozdĺž osí. `printer.dowels` prijíma napríklad `{"axis":"x","offset_mm":0,"positions_mm":[[10,12]],"diameter_mm":4,"depth_mm":4,"clearance_mm":0.2}`. Priečne súradnice sú v poradí zostávajúcich osí a vzťahujú sa na výslednú geometriu. Režimy sa používajú po jednom. Kontrola hrúbky používa vzorky lúčov a orientáciu skúša v šiestich polohách. Výpočet spotreby filamentu zostáva na sliceri.

Pre merané alebo rekonštruované vzorky s parametrami UV je dostupné `PYTHONPATH=scripts python -m recon3d fit-surface vzorky.npz plocha`. NPZ má obsahovať `uv`, `xyz` a voliteľne `confidence`. Výstup obsahuje kontrolné body, váhy, uzly, triangulovanú plochu a render. Spojenia G0/G1/G2 a meranie krivosti sú súčasťou `recon3d.surfaces`.

## Testy

```bash
OPENBLAS_NUM_THREADS=1 RECON3D_DISABLE=cv2,skimage PYTHONPATH=scripts \
  python -m unittest discover -s tests -v
```

Reálny test používa rectifikovaný stereo pár Aloe z oficiálnych vzoriek OpenCV. Stiahni [ľavý záber](https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/aloeL.jpg) a [pravý záber](https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/aloeR.jpg) a nastav `RECON3D_REAL_STEREO` na priečinok s týmito súbormi. Test overuje SHA-256, zhodu obrazových bodov a hustotu konzistentnej disparity. Známe rozmery geometrie sa overujú na syntetických scenároch.
