# 3D Modeling Thinker 0.16.1

## Opravené
- Automatická korekcia: výber upravovaných vrcholov vyhadzoval všetky vrcholy obrysu,
  takže korekcia niekedy skončila s "0 upravených vrcholov". Výber teraz rozširuje
  oblasť o jeden prstenec stien a vracia všetky jej vrcholy. Zamknuté vrcholy mimo
  oblasti sa nehýbu.
- Lineárny riešiteľ krokov už nezastaví predčasne (iter_lim 65 nezmenený; testované).
- Predvolené rozlíšenie objemu 48 -> 96 (`volume_resolution`).
- Pridané regresné testy: globálna chyba šírky sa koriguje; lokálna chyba nehýbe
  správnou časťou (posun 0,0 mm mimo chybnej oblasti).

## Overené (syntetický test, elipsoid 200 x 75 x 60 mm, šírka +13 %)
- Pred opravou: 0 upravených vrcholov, šírka 84,86 mm.
- Po oprave: 246 upravených vrcholov, šírka 83,71 mm (chyba 11,6 %), účelová funkcia 0,067 -> 0,043.
- Lokálna chyba: účelová funkcia 0,0149 -> 0,0032, zadná polovica bez zmeny.

## Stále otvorené
- Kalibrácia kamier: automatická registrácia na fotkách zlyháva. Treba pôvodné fotky
  a kalibračné body; bez nich nemožno overiť.
- Hĺbkové mapy: plugin nemá hĺbkový model; bez neho sa hĺbkový člen nepoužije.
- Rekonštrukcia jednotlivých dielov (kapota, blatníky, svetlá) nie je implementovaná.
- Lokálny optimalizátor sa zastaví na 83,7 mm pri cieli 75 mm. Presnejší výsledok
  vyžaduje silnejší algoritmus (napr. hrubo-jemná optimalizácia alebo gradient
  z diferenciálneho renderu).
- Hľadanie na internete nie je implementované.
