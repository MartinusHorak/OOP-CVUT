# Detekce a počítání podložek z fotografií

**Martin Horák**  
Semestrální práce z předmětu Objektově orientované programování

Cílem mé semestrální práce bylo vytvořit konzolovou aplikaci v Pythonu, která na fotografii pořízené shora rozpozná a spočítá ploché podložky. Pro zpracování obrazu jsem použil knihovnu OpenCV. Zajímalo mě, jak se na výsledném počtu podložek projeví změna osvětlení při použití Otsuova a adaptivního prahování.

Jako plné kotouče jsem použil mince. Ty mají podobně jako podložky kruhový obrys, a proto jsem při detekci kromě vnějšího obrysu kontroloval také přítomnost a polohu otvoru.

## Použité knihovny

Pro realizaci semestrální práce jsem použil následující externí knihovny.

| Knihovna | Verze | Využití |
|---|---|---|
| NumPy | >= 1.24, < 3 | Práce s obrazovými daty a maticemi |
| OpenCV (opencv-python) | >= 4.8, < 5 | Zpracování obrazu, segmentace a detekce kontur |

Dále jsem využil moduly standardní knihovny Pythonu
`abc`, `argparse`, `csv`, `math` a `pathlib`,
které nevyžadují dodatečnou instalaci.

Externí knihovny lze nainstalovat prostřednictvím
souboru `requirements.txt` pomocí příkazu

    python -m pip install -r requirements.txt

Při spuštění bez parametrů program zpracuje oběma metodami všech deset fotografií ze složky `Data`. Výsledky uloží do složky `Results/porovnani`. Při opakovaném spuštění se stejnojmenné soubory přepíšou.

### Zpracování jedné fotografie adaptivním prahováním

```powershell
python main_sem.py Data/washers_08.webp --method adaptive --output Results/jeden
```

### Porovnání obou metod s uložením do samostatné složky

```powershell
python main_sem.py Data --method both --channel auto --block-size 101 --c 4 --output Results/kontrola
```

Parametr `--method` umožňuje zvolit Otsuovo prahování (`otsu`), adaptivní prahování (`adaptive`) nebo obě metody (`both`). Přehled všech parametrů lze zobrazit příkazem `python main_sem.py --help`.

Ručně určené počty podložek jsou uloženy v souboru `Data/pocty.csv`. Program přiřazuje počty k fotografiím podle názvu souboru včetně přípony. Cestu k jinému souboru s ručními počty lze zadat parametrem `--truth`.

## Struktura programu

Zpracování fotografie jsem rozdělil na přípravu obrazu, segmentaci a detekci podložek. Obě metody segmentace mají společné rozhraní, takže při změně metody zůstává postup detekce stejný.

| Třída | Modul | Funkce |
|---|---|---|
| `Segmenter` | `segmentation.py` | Abstraktní třída předepisuje metodu `segment`, která přijímá jednokanálový obraz a vrací binární masku. |
| `OtsuSegmenter` | `segmentation.py` | Určuje jeden práh pro celý obraz na základě histogramu. |
| `AdaptiveSegmenter` | `segmentation.py` | Pro každý pixel vypočítá práh z průměru hodnot v jeho okolí a odečte konstantu C. |
| `WasherDetector` | `detection.py` | Vyhledává vnější a vnitřní kontury, posuzuje jejich tvar a slučuje detekce z obou průchodů. |
| `WasherCounter` | `counter.py` | Řídí zpracování snímku, počítá podložky a vyznačuje je ve fotografii. |

V souboru `main_sem.py` se podle zadaných parametrů vytvoří instance příslušných tříd. Při vytváření objektu `WasherCounter` se mu předá zvolená metoda segmentace a detektor. Soubor `main_sem.py` dále zajišťuje načítání fotografií, ukládání výstupů a vyhodnocení výsledků.

## Postup zpracování fotografie

Při prvních pokusech jsem zjistil, že převod do odstínů šedi fungoval lépe na světlém papíru, zatímco na dřevěném a červeném podkladu se mi více osvědčil barevný kanál b* prostoru Lab. Proto jsem do programu doplnil automatickou volbu kanálu.

1. Pokud je delší strana fotografie větší než 1 200 pixelů, program snímek poměrně zmenší. Poté použije Gaussův filtr o velikosti 9 × 9 pixelů.
2. V režimu `auto` program vypočítá medián sytosti barev v prostoru HSV. Při hodnotě vyšší než 40 použije kanál b* prostoru Lab. V ostatních případech převede snímek do odstínů šedi a koriguje nerovnoměrné osvětlení. Jas pozadí odhadne mediánovým filtrem na zmenšeném snímku.
3. Vlivem odlesků mohou být některé podložky světlejší než podklad a jiné tmavší. Zvolenou metodu prahování proto program použije na připravený obraz i na jeho negativ. Obě masky následně upraví morfologickým uzavřením a otevřením.
4. Pomocí funkce `cv2.findContours` v režimu `RETR_TREE` program vyhledá obrysy a určí, které obrysy leží uvnitř ostatních. U možného otvoru kontroluje jeho kruhovitost, poměr plochy otvoru k ploše vnějšího obrysu a vzdálenost jejich středů.
5. Detekce z obou průchodů se sloučí podle polohy středů, aby se stejná podložka nezapočítala dvakrát.

U dvoubarevných mincí se po prahování někdy objevil zdánlivý otvor. Využil jsem proto toho, že podložky na jedné fotografii mají přibližně stejný průměr. Pokud program najde alespoň tři předměty s vyhovujícím otvorem, vyřadí ty, jejichž vnější poloměr přesahuje 1,45násobek mediánu těchto poloměrů. Při použití podložek různých velikostí může toto omezení vést k vyřazení větší podložky.

## Výstupy programu

Ve složkách `otsu` a `adaptive` jsou pro každou fotografii uloženy dva obrázky.

- `*_detekce.png` obsahuje očíslované podložky. Zeleně je vyznačen vnější obrys, modře otvor a oranžově obrysy předmětů, které program vyhodnotil jako kruhové, ale nezapočítal je.
- `*_maska.png` obsahuje vedle sebe binární masky zpracovaného obrazu a jeho negativu.

Soubor [vysledky.csv](Results/porovnani/vysledky.csv) obsahuje výsledky pro jednotlivé fotografie. Souhrnné vyhodnocení obou metod je v souboru [porovnani.csv](Results/porovnani/porovnani.csv).

## Vyhodnocení

Pro porovnání jsem pořídil deset fotografií. Na snímcích 05 a 06 je pět podložek, na snímcích 07 a 08 deset a na posledních dvou snímcích patnáct. V každé dvojici jsem změnil osvětlení. Do porovnání jsem zahrnul i obtížnější případy. Na snímku 02 se dvě podložky překrývají a na snímku 03 se některé předměty dotýkají.

Pro všechny fotografie jsem použil automatickou volbu kanálu. U adaptivního prahování jsem nastavil velikost okolí na 101 × 101 pixelů a konstantu C na 4.

| Snímek | Ručně | Otsu | Adaptivní |
|---|---:|---:|---:|
| 01 | 23 | 17 | 21 |
| 02 | 26 | 12 | 21 |
| 03 | 26 | 4 | 23 |
| 04 | 10 | 9 | 9 |
| 05 | 5 | 3 | 4 |
| 06 | 5 | 3 | 5 |
| 07 | 10 | 10 | 9 |
| 08 | 10 | 8 | 10 |
| 09 | 15 | 13 | 14 |
| 10 | 15 | 12 | 11 |

U každé fotografie jsem porovnal počet podložek určený programem s ručním počtem. Sledoval jsem podíl fotografií, u kterých se oba počty přesně shodovaly, a průměrnou absolutní chybu (MAE). Tu jsem vypočítal jako součet absolutních rozdílů obou počtů dělený počtem fotografií.

| Metoda | Přesná shoda | MAE na snímek |
|---|---:|---:|
| Otsuovo prahování | 1 z 10 (10 %) | 5,4 ks |
| Adaptivní prahování | 2 z 10 (20 %) | 1,8 ks |

## Závěr

Na pořízených fotografiích se mi lépe osvědčilo adaptivní prahování. Největší rozdíl mezi metodami jsem zaznamenal na snímku 03 s červeným podkladem. Z celkových 26 podložek program při Otsuově prahování našel 4 a při adaptivním prahování 23. Na snímku 07 naopak Otsuova metoda určila počet správně, zatímco při adaptivním prahování program jednu podložku vynechal.

Přestože byla průměrná absolutní chyba u adaptivního prahování třikrát menší, přesný počet se podařilo určit pouze u dvou fotografií. Obtíže při detekci působily zejména odlesky na kovovém povrchu a vzájemný dotyk podložek. Parametry jsem volil na stejné sadě fotografií, na které jsem obě metody porovnával. Pro ověření, jak dobře zvolené nastavení funguje v dalších podmínkách, by bylo vhodné použít novou sadu snímků.
