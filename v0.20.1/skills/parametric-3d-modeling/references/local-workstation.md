# Práca na vlastnom počítači

3D Modeling Thinker pracuje v projekte otvorenom v desktopovej aplikácii ChatGPT na Macu alebo Windows PC. Ak zadávaš prácu z mobilu, vyber v mobilnom Codexe tento počítač a projekt. Súbory, Blender a Autodesk Fusion poskytuje vybraný počítač.

## Spojenie z mobilu

1. Na počítači otvor **ChatGPT → Settings → Connections → Control this Mac or PC → Set up**. Podľa verzie aplikácie môže byť tlačidlo označené **Add**. Potvrď prístup.
2. Naskenuj zobrazený QR kód mobilom a potvrď pripojenie v rovnakom účte a pracovnom priestore.
3. V mobilnom ChatGPT otvor **Codex** (v niektorých verziách **Remote**). Vyber názov počítača a lokálny projekt. Počítač musí zostať zapnutý, online a s otvorenou desktopovou aplikáciou.

[Oficiálny postup ChatGPT](https://learn.chatgpt.com/docs/remote-connections)

## Prvá skúška v projekte

Pridaj model do otvoreného projektu a zadaj napríklad:

> Použi 3D Modeling Thinker na tomto počítači. Over priečinok projektu a Blender. Vyrenderuj BMW.glb do BMW-lokalny-nahlad.png.

Plugin overí projekt a dostupný Blender. Potom otvorí model v lokálnom Blenderi na pozadí a uloží nový PNG do projektu. Pri práci priamo v desktopovej aplikácii stačí otvoriť lokálny projekt a zadať rovnakú úlohu.

Príkazy pre lokálnu reláciu, kde `CESTA_K_SKRIPTU` je skutočná cesta ku skriptu v nainštalovanom skille:

```text
python CESTA_K_SKRIPTU/local_workstation.py --project . doctor
python CESTA_K_SKRIPTU/local_workstation.py --project . preview BMW.glb BMW-lokalny-nahlad.png
```

Na macOS môže mať interpret názov `python3` a na Windows ho môžeš spustiť cez `py -3`. Použi Python 3.10+ a nainštalovaný Blender. Ak sa Blender nenájde v bežnom umiestnení, použiteľnú cestu k nemu môžeš zadať explicitne.

## Natívne modelovanie vo Fusion

Na tom istom počítači otvor Autodesk Fusion a zapni **Preferences → General → API → Fusion MCP Server**. V lokálnom projekte potom môžeš zadať:

> Použi natívny Autodesk Fusion MCP. Over pripojenie a povedz mi názov a jednotky aktívneho návrhu.

Čítanie aktívneho návrhu overí spojenie pred úpravou. Úlohy vo Fusion potrebuje hostiteľský počítač s bežiacim Fusion a dostupným lokálnym MCP v danej relácii. [Postup Autodesk](https://help.autodesk.com/cloudhelp/ENU/ADSKMCP-FusionDesktopMcp/files/ADSKMCP_FusionDesktopMcp_connecting_to_the_fusion_mcp_server_html.html)
