# GeoLoc

Im Folgenden wird beschrieben, wie die in GeoLoc implementierten Modelle evaluiert werden können. Für die Modelle SegVLAD und AnyLoc werden sowohl die Evaluation 
mit der ursprünglichen Pipeline der SegVLAD Autoren als auch die entsprechende Implementierung in GeoLoc erläutert. Die ursprüngliche Pipeline wurde dabei zur 
Verbesserung der Performance angepasst.
Beide Ansätze verwenden dieselbe Evaluationspipeline, die in GeoLoc durch die Funktion `run_vpr_eval` implementiert ist. Im Vergleich zur ursprünglichen SegVLAD 
Pipeline wurde diese um zusätzliche Funktionalitäten erweitert. Alle Ausgaben werden in einen `results` Ordner gespeichert. 

## Voraussetzungen

Für die Evaluation sind folgende Voraussetzungen erforderlich:

- Für die Durchführung der Evaluation wird CUDA vorausgesetzt.
- Erstelle für jeden Datensatz einen Ordner `data` und kopiere den jeweiligen Datensatz in diesen Ordner. Die Datensätze entsprechen den Versionen der Arbeitsgruppe. WildCross ist über die Uni Cloud geteilt. In diesen füge wenn nötig die Ground Truth (als klein gt) als Ordner hinzu. Diese wird automatisch erkannt.
- Erstelle einen Ordner `weights`, der die Modellgewichte enthält. Füge die folgenden Gewichte hinzu:
    - **SAM 3**: Beantrage Zugang zum Modell auf https://huggingface.co/facebook/sam3, lade die Datei `sam3.pt` herunter und füge sie dem Ordner hinzu.
    - Lade die Datei `sam_dino_models.zip` von https://adelaideuniversity.app.box.com/s/199q2lpvy3psm5qgfagvh25r9c51ey6b herunter und entpacke sie in den Ordner `weights`. Der Link wurde dem GitHub Repository von SegVLAD (https://github.com/AnyLoc/Revisit-Anything) entnommen.
    - **DELF**: Lade die Gewichte von DELF von https://www.kaggle.com/models/google/delf/tensorFlow1/ herunter und entpacke die Datei in den `weights` Ordner

## Installation

Die Abhängigkeiten werden mit `uv` verwaltet. Installiere `uv` mit folgendem Befehl:

```bash
pip install uv
```

Installiere anschließend die Projektabhängigkeiten aus der Datei `pyproject.toml`, 
einschließlich einer funktionierenden Konfiguration für Faiss für CUDA, mit dem folgenden Befehl:

```bash
uv sync
```

## Ausführung der Evaluation

Im folgenden werden die nötigen Schritte zur Evaluation der Modelle beschrieben.

### BoQ

BoQ wird als Vergleichsmodell verwendet. Die Implementierung integriert die Pipeline aus 
[Bag-of-Queries (BoQ)](https://github.com/amaralibey/Bag-of-Queries) in GeoLoc. 
Für die Evaluation werden die Berechnung der Deskriptoren und die Ausführung der Evaluation unterschieden. 
Erstere wird mit folgendem Befehl ausgeführt:

```bash
uv run execute.py --data Dataset --splits split1 split2 ... --config configs/experiments/BoQ/extract.yaml
```
Die config Datei `extract.yaml` muss dabei **nicht** verändert werden. Die Evaluation kann dann folgendermaßen
durchgeführt werden: 
```bash
uv run execute.py --data Dataset --db Database --q Query --config configs/experiments/BoQ/eval.yaml
```

### VSR

Das VSR-Modell wurde in GeoLoc auf Basis der MATLAB-Version der Autoren implementiert (https://www.tu-chemnitz.de/etit/proaut/en/research/vsa.html).

Im Ordner `configs/models/SAM/segmentation` sind verschiedene Konfigurationen für SAM 3 und SegFormer definiert. Dabei müssen in der **jeweiligen Konfigurationsdatei die Bildhöhe und Bildbreite angepasst werden**.
Anschließend kann SAM 3 bzw. SegFormer auf einen Datensatz wie folgt angewendet werden:

```bash
uv run execute.py --data Dataset --splits split1 split2 ... --config configs/models/SAM/segmentation/{choose_segmentation_config}
```

DELF Features können wie folgt extrahiert werden:

```bash
uv run execute.py --data Dataset --splits split1 split2 ... --config configs/models/SAM/vpr/delf.yaml
```

Sobald die Masken und DELF Features vorliegen, kann der VSR Deskriptor berechnet werden:

```bash
uv run execute.py --data Dataset --splits split1 split2 ... --config configs/models/SAM/vpr/vsr.yaml
```

Hierbei muss die Datei `vsr.yaml` entsprechend der gewünschten Maskenkonfiguration angepasst werden. Die Abhängigkeiten werden im folgenden Beispiel illustriert:

```yaml
model: VSR
version: V1
config:
  save_path: results/SAM/vsr/{coarse, base, fine, segformer}
  path:
    - results/SAM/delf
    - results/SAM/segmentation/{sam3_coarse, sam3, sam3_fine, segformer}
  nDims: 4096
  nFeat: 200
  num_classes: Anzahl der definierten Klassen (z. B. 23 für fine + unstrukturiert)
  min_mask_area: 10
scripts:
  - encode
```

Schließlich kann dann die Evaluation durchgeführt werden:
```bash
uv run execute.py --data Dataset --db Database --q Query --config configs/experiments/SAM/{eval_coase, eval, eval_fine, eval_segformer}.yaml
```

### SegVLAD und AnyLoc

SegVLAD und AnyLoc wurden in GeoLoc auf Basis von https://github.com/AnyLoc/Revisit-Anything implementiert. 
Zusätzlich wurden Experimente mit der Pipeline aus https://github.com/AnyLoc/Revisit-Anything durchgeführt, die im Ordner `old_segvlad_pipeline` zu finden ist
und zur Steigerung der Performance angepasst wurde. 

Daher werden im Folgenden zwei unterschiedliche Vorgehensweisen für die einzelnen Verarbeitungsschritte beschrieben. Aufgrund unterschiedlicher Maskenformate sind die SAM Masken der beiden Ansätze jedoch **nicht miteinander kompatibel**.
Die Ausgaben (DINO, Masken, ...) der alten Pipeline werden im Ordner `results/SegVLAD/out` gespeichert. 

SAM Masken können mit den folgenden Befehlen generiert werden:

**Alt:**
```bash
uv run old_segvlad_pipeline/place_rec_SAM_DINO.py --dataset Dataset --method MultiSAM
```

**Neu:**
```bash
uv run execute.py --data Dataset --splits split1 split2 ... --config configs/models/SegVLAD/segmentation.yaml
```

Die Option `MultiSAM` generiert dabei die Masken für alle Splits. Im zweiten Ansatz müssen die Bildhöhe und -breite in `segmentation.yaml` entsprechend an den Datensatz angepasst werden.

DINOV2(PreT und FineT) Features können mit folgenden Befehlen extrahiert werden:

**FineT + Old**:
```bash
uv run old_segvlad_pipeline/place_rec_DINO_finetuned.py --dataset Dataset
```

**FineT + New**:
```bash
uv run execute.py --data Dataset --splits split1 split2 ... --config configs/models/SegVLAD/dino.yaml
```

**PreT + Old**:
```bash
uv run old_segvlad_pipeline/place_rec_SAM_DINO.py --dataset Dataset --method MultiDINO
```

PreT Extraktion ist in GeoLoc nicht implementiert. Die nötige Konfiguration aus `old_segvlad_pipeline/place_rec_global_config.py` ist für PreT nur für den
Nordland Datensatz definiert. 
Bildhöhe und -breite müssen in `dino.yaml` entsprechend an den Datensatz angepasst werden.
Hier muss aufgepasst werden, da der Code auch bei falschen Werten durch das Skalieren des Bildes noch funktioniert, dabei jedoch das Seitenverhältnis zerstört wird.

Für beide Methoden werden VLAD Cluster Center für die Datenbank Splits benötigt. Dieser werden mit folgeden Befehlen berechnet:

**Old**:
```bash
uv run old_segvlad_pipeline/vlad_c_centers_pt_gen_finetuned.py --dataset Dataset --split Split
```

**New**:
```bash
uv run execute.py --data Dataset --splits split_to_compute_cluster_centers --config configs/models/SegVLAD/kmeans.yaml
```

Für die alte Pipeline lässt sich mit der Option `--preT` die Cluster Center für den PreT Backbone bestimmen. 

Zur Evaluation von SegVLAD und AnyLoc können dann folgende Befehle angewandt werden:

**AnyLoc + Old**:
```bash
uv run old_segvlad_pipeline/place_rec_main_finetuned.py --dataset Dataset --experiment exp1_global_Anyloc --vocab-vlad map --db Database --query Query
```

**AnyLoc + Neu**:
```bash
uv run execute.py --data Dataset --db Database --q Query --config configs/experiments/AnyLoc/eval.yaml
```

**SegVLAD + Old**:
```bash
uv run old_segvlad_pipeline/place_rec_main_finetuned.py --dataset Dataset --experiment exp7_global_SegLoc_VLAD_o3 --vocab-vlad map --db Database --query Query
```

**SegVLAD + Neu**:
```bash
uv run execute.py --data Dataset --db Database --q Query --config configs/experiments/SegVLAD/eval.yaml
```

Für die alte Pipeline lässt sich mit der Option `--preT` die Evaluation für den PreT Backbone bestimmen. 