# Zadanie rozvoja rekonštrukcie

Cieľ je dostať z jednej až viacerých fotografií, požadovanej veľkosti a počtu farieb skutočnú geometriu a jej overiteľnú revíziu. Dve fotografie nedokážu jednoznačne určiť skryté plochy a absolútnu mierku. Rozhoduj podľa geometrickej vernosti, kalibrácie, dôkazov z obrazov a výsledku merania. Počet trojuholníkov sám o sebe nevypovedá o správnosti modelu.

## Čo sa ukázalo pri BMW

| Oblasť | Problém | Potrebné meranie alebo zlepšenie |
| --- | --- | --- |
| Kapota | Príliš plochá | Zakrivenie plochy, prelis a jeho spoľahlivosť pri odleskoch |
| Predná maska | Chybný obrys | Samostatná kontúra masky z fotografií |
| Svetlomety | Nesprávne proporcie | Kalibrovaná segmentácia a lokálne meranie svetlometov |
| Blatníky | Neprirodzená krivosť | Adaptívne vzorkovanie a fit povrchov pri oblúkoch |
| Dvere | Rovná plocha | Lokálne deformácie a meranie povrchov |
| Okná | Nepresné tvary | Hranice zasklenia a kontrola dielov v oboch záberoch |
| Nárazníky | Hranaté prechody | Plynulé spojenie plôch s rešpektovaním ostrých hrán |
| Karoséria | Nesedeli proporcie | Kalibrácia kamier a porovnanie renderov |
| Overenie | Prevažne vizuálne posúdenie | IoU, chyby hraníc, reprojekcia, geometria a neistota |

Približne tri milióny trojuholníkov pri predchádzajúcom modeli nestačili na správny tvar. Pri súvislom hladkom paneli má zmysel kontrolovať G2. Hrana a škára medzi samostatnými dielmi môžu byť zámerne ostré.

## Moduly a stav 0.13.0

| Oblasť | V plugine | Ďalšia práca alebo vstupy |
| --- | --- | --- |
| Analýza fotografií | Maska objektu, lokálne farebné oblasti, hrany, kontúry, párovanie bodov, kalibrácia, Brown–Conrady korekcia a stereorektifikácia. Heuristiky obrazovej symetrie, odleskov a dôvery. | Sémantická segmentácia vyžaduje označené diely alebo používateľov ONNX model. Symetria je obrazová. Odlesky a neistota potrebujú ďalšie overenie na lesklých karosériách. |
| Rekonštrukcia | Triangulácia, SfM s referenčnou dvojicou, husté stereo, fúzia z viacerých párov, siluetový objem, fúzia bodov, normály PCA, TSDF a implicitná izoplocha. Mierka z rozmeru alebo kalibrácie. | Monokulárna hĺbka vyžaduje zladený ONNX model alebo mapu hĺbky. Poisson má voliteľný adaptér Open3D. Neviditeľný povrch je geometrický odhad z objemu a jeho hraníc. |
| Presné plochy | Racionálne NURBS, B-spline, Bézier ako spline s jedným intervalom, fitovanie UV/XYZ a krivosť. Meranie G0/G1/G2 a vyrovnanie kompatibilných jednotkových plôch. Adaptívne delenie siete, vyhladenie so zachovaním hrán a lokálna korekcia. | Automatické odvodenie celej sústavy karosárskych CAD plôch, voľné spojenie racionálnych plôch a nová štvoruholníková retopológia zostávajú otvorené. Subdivízne vyhladzovanie typu Catmull–Clark zostáva otvorené. |
| Inverzné renderovanie | CPU rasterizácia, spojité pokrytie pozdĺž viditeľných hrán a analytické derivácie pokrytia a projekcie. Optimalizácia siluety, označených dielov, reprojekcie plôch a hĺbky od hrubého rozlíšenia po jemné. | Úplná diferenciácia zakrytí, materiálov a osvetlenia a GPU backend PyTorch3D zostávajú otvorené. |
| Príprava tlače | Kontrola uzavretia, vinutia, vzorkovanej hrúbky a trysky, malé rovinné uzávery, orientácia, veľkosť tlačovej plochy, kontrola samopriečnikov, samostatné uzavreté diely bez AMS, voliteľné delenie a kolíky. | Hrúbka je vzorkovaná. CPU prieniky majú rozpočet a kontrolujú nesusedné trojuholníky. Plánovanie dráh, spotreba filamentu a automatické zosilňovanie detailov podľa dýzy vyžadujú slicer alebo ďalšiu implementáciu. |
| Backend a rozšírenia | NumPy a SciPy pre CPU, Pillow pre fotografie, OpenCV voliteľne, NURBS cez SciPy, Manifold pre deliace operácie, voliteľné adaptéry Open3D a ONNX. Pôvodná vetva CAD používa aj CadQuery a export farieb cez lib3mf. | Externé COLMAP/OpenMVS, konkrétna integrácia váh Depth Anything V2, PyTorch3D, samostatné adaptéry Geomdl a Trimesh zostávajú otvorené. |

## Kontrolná slučka a pravidlá vývoja

1. Analyzuj fotografie, masky, kontúry a odlesky. Na odhad kamery použi zodpovedajúce body alebo uloženú kalibráciu.
2. Vytvor východiskový 3D objem alebo načítaj používateľovu sieť. Stanov diely, ktoré sa smú meniť, a tie, ktorých vrcholy treba zachovať.
3. Renderuj geometriu z uhlov pôvodných fotografií. Meraj chyby siluety, hraníc, dielov a dostupnej hĺbky. Zaznamenaj reprojekciu, kvalitu siete a čas.
4. Uprav chybnú oblasť. Opakuj meranie na rovnakom referenčnom zábere a zachovaj najlepšiu overenú revíziu. Označ nameranú, rekonštruovanú, zachovanú a odhadnutú geometriu.
5. Skontroluj mierku, počet farieb, hrúbku, otvorené plochy a kolízie. Pri tlači po častiach over diely, vôľu kolíkov a limity tlačiarne.
6. Znovu otvor export. Ku 3MF alebo editovateľnému modelu vždy pripoj náhľad priamo z exportovanej geometrie a merania.
7. Pri každej ukončenej etape zachovaj stiahnuteľnú úplnú zálohu, otestuj známe tvary aj reálne fotografie a zachovaj existujúce CAD operácie, 3MF a vyhľadávanie nástrojov.

Poradie vývoja podľa pôvodného zadania začína fotorekonštrukciou, inverzným renderovaním, kalibráciou a segmentáciou (10/10). Pokračuje NURBS/G2 a lokálnymi detailmi (9/10), prípravou tlače, viacfarebnými dielmi bez AMS, časom výpočtu a pamäťou (8/10) a ďalšími exportnými formátmi (5/10). Ide o priority vývoja.

Súbor [claude-recon3d-original.txt](claude-recon3d-original.txt) zachováva dodané neúplné úryvky `render.py`, `camera.py`, `mesh.py` a `util.py`. V balíku `scripts/recon3d/` sú doplnené spustiteľné moduly. Segmentácia a obrazové príznaky boli implementované z popisu a snímok obrazovky.
