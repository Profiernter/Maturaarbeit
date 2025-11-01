# 🧩 Fraktale Bildanalyse mit der Box-Counting-Methode

Dieses Projekt analysiert Bilder, um deren **fraktale Dimension** mit der **Box-Counting-Methode** zu bestimmen.  
Es kann beliebige Bilder verarbeiten und liefert Kennwerte, die die geometrische Komplexität oder Selbstähnlichkeit der Struktur beschreiben.

## 📘 Überblick

Die fraktale Dimension misst, wie detailreich oder „raumfüllend“ eine Struktur bei unterschiedlichen Massstäben ist.  
Dieses Tool erzeugt eine binarisierte Version des Bildes, führt eine Box-Counting-Analyse über verschiedene Grössen durch und bestimmt aus der doppelt-logarithmischen Darstellung die fraktale Dimension.

**Typische Interpretation:**
- **D < 1.3** → einfache, lineare oder dünne Strukturen  
- **1.3 ≤ D < 1.7** → mässig komplex, fraktalähnlich  
- **1.7 ≤ D < 2.0** → stark komplexe 2D-Strukturen  
- **D ≈ 2.0** → nahezu raumfüllend (dichte Textur)

---

## 🗂️ Dateien

| Datei | Beschreibung |
|--------|----------------|
| `analyze_image.py` | Hauptprogramm zum Laden, Schwellenwertanpassen, Analysieren und Visualisieren der Fraktaleigenschaften eines Bildes |
| `boxcount.py` | Implementiert den Box-Counting-Algorithmus und berechnet die fraktale Dimension |
| (optional) Bilddateien | `.png`, `.jpg`, `.bmp`, `.tiff` usw., im gleichen Verzeichnis abgelegt |

---

## ⚙️ Abhängigkeiten

Notwendige Bibliotheken installieren:

```bash
pip install numpy pillow matplotlib
```

Wird verwendet für:
- **NumPy** → numerische Berechnungen  
- **Pillow (PIL)** → Laden und Umwandeln von Bildern  
- **Matplotlib** → Visualisierung und Diagramme (optional, aber empfohlen)

---

## 🚀 Verwendung

Das Skript wird über die Kommandozeile im Projektordner gestartet.

### 1. Alle Bilder im Verzeichnis analysieren

```bash
python analyze_image.py --all
```

### 2. Ein bestimmtes Bild analysieren

```bash
python analyze_image.py bildname.jpg
```

### 3. Interaktiver Modus (Schwellenwert anpassen)

```bash
python analyze_image.py bildname.jpg --interactive
```

### 4. Automatische Bildauswahl

```bash
python analyze_image.py
```

### 5. Ergebnisse speichern

Speichert alle Resultate im Ordner `analysis_results/`:

```bash
python analyze_image.py bildname.jpg --save
```

---

## 📊 Ausgaben

Für jedes analysierte Bild werden folgende Ergebnisse erzeugt:
- **Fraktale Dimension (D)** und Standardabweichung  
- Log–Log **Box-Counting-Diagramm**  
- Optionaler **interaktiver Schwellenwertregler**  
- Optional gespeicherte Dateien in `analysis_results/`:
  - Textzusammenfassung (`_analysis.txt`)
  - CSV-Datei mit `(box_size, box_count)` Daten

---

## 🧠 Funktionsweise

1. **Bild laden und vorverarbeiten**  
   - Umwandlung in Graustufen  
   - Automatische oder manuelle Schwellenwertbestimmung zur Erzeugung eines Binärbildes  

2. **Box-Counting**  
   - Zählt, wie viele Boxen \( N \) einen Teil der Struktur bei verschiedenen Grössen \( r \) enthalten  
   - Stellt die Skalierung \( N(r) \propto r^{-D} \) dar  

3. **Lineare Regression im Log–Log-Diagramm**  
   - Bestimmt die Steigung → fraktale Dimension \( D \)

4. **Optionale Interpretation & Visualisierung**

---

## 🧩 Beispiel (Zufällige fraktale Menge)

Man kann auch synthetische Fraktale erzeugen:

```python
from boxcount import randcantor, boxcount, calculate_fractal_dimension

# Zufällige 2D-Cantor-Menge generieren
c = randcantor(p=0.7, n=256, d=2, show=True)

# Analysieren
n, r = boxcount(c, plot_type='plot')
df, std_df = calculate_fractal_dimension(n, r)
print(f"Fraktale Dimension ≈ {df:.3f} ± {std_df:.3f}")
```

---
