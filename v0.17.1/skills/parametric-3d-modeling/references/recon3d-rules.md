# Pravidlá rekonštrukcie a vývoja

1. Vyvíjaj 3D Modeling Thinker ako systém automatickej rekonštrukcie, modelovania a optimalizácie skutočnej 3D geometrie z jednej až viacerých referenčných fotografií. Pri jednej fotografii používaj dostupnú hĺbku alebo východiskový 3D model a zobraz neistotu skrytých plôch.
2. Uprednostni geometrickú vernosť originálu. Predvolený digitálny rozmerový cieľ je 0,001 mm. Presnosť voči originálu dolož meraním s uvedenou neistotou. Počet trojuholníkov prispôsob mierke, detailu, priebehu zakrivenia a rozpočtu výpočtu.
3. Používaj spustiteľné algoritmy na analýzu obrazu, segmentáciu, kalibráciu, odhad hĺbky, rekonštrukciu povrchov, NURBS, G1/G2, diferenciálne renderovanie, mapovanie odchýlok a iteratívnu lokálnu optimalizáciu. Rozsah použitého algoritmu popíš podľa skutočného behu.
4. Existujúci model načítaj s jeho mierkou a súradnicami. Pred korekciou ho porovnaj s fotografiami z príslušných kamier. Opravuj vybrané chybné časti. Vrcholy správnych častí a zdieľané vrcholy na hranici úpravy zamkni.
5. Zaznamenaj pôvod každej plochy. Rozlišuj nameranú, rekonštruovanú, zachovanú a odhadnutú geometriu. Pri párovaní fotografií a hodnotení výsledku zohľadni odlesky, osvetlenie, perspektívu a zakrytie.
6. Zabezpeč základný beh na CPU a využívaj dostupné voliteľné akcelerované spracovanie. Obmedz rozlíšenie, počet vzoriek a čas optimalizácie. Postupuj od hrubej geometrie k jemným detailom.
7. Po každej iterácii zaznamenaj chybu siluety, reprojekčnú chybu dostupných pozorovaní, geometrické odchýlky, kvalitu siete a čas. Keď chýba podklad na niektoré meranie, ulož `null`. Zmeny vrcholov merané voči vstupu uveď samostatne. Zachovaj najlepší overený stav.
8. Automatické testy spúšťaj na syntetických objektoch so známou geometriou aj na skutočných referenčných fotografiách. Pri zmene exportu over súbor jeho opätovným načítaním.
9. Zachovaj existujúce CAD operácie, export 3MF a funkčné moduly. Po dokončení každého modulu vytvor stiahnuteľnú úplnú zálohu projektu. Stav rozpracovaných funkcií uvádzaj podľa dostupnej implementácie a testov.
10. Ku každému odovzdanému 3D modelu vytvor náhľad renderovaním priamo z opätovne načítanej exportovanej geometrie. Pripoj ho k súborom modelu.
