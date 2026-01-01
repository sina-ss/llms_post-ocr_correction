# Explanation of bln600.ipynb: Post-OCR Correction of Historical Newspapers

## Article Overview: Leveraging LLMs for Post-OCR Correction of Historical Newspapers

This Jupyter notebook is part of the research presented at the Third Workshop on Language Technologies for Historical and Ancient Languages (LT4HALA) at LREC-COLING-2024. The research focuses on using Large Language Models (LLMs) to automatically correct Optical Character Recognition (OCR) errors in historical newspaper texts.

### Research Context

**Problem**: Historical newspapers digitized through OCR often contain errors due to:

- Poor print quality of aged documents
- Non-standard fonts and typography from the 19th century
- Degraded paper conditions
- Variations in printing standards

**Solution**: The research explores using modern LLMs (Large Language Models) to perform post-OCR correction, automatically fixing errors by learning patterns between OCR output and human-corrected ground truth.

### The BLN600 Dataset

The notebook uses **BLN600**, a parallel corpus containing:

- **600 samples** of 19th century British newspaper articles
- Each sample has both the **OCR Text** (machine-generated, with errors) and **Ground Truth** (human-corrected)
- Text spans from **1830s to 1890s**
- Multiple publications included

**Dataset Citation**: DOI: https://doi.org/10.15131/shef.data.25439023

---

## Code Walkthrough

### 1. Environment Setup

```python
!pip install Levenshtein
```

The notebook begins by installing the Levenshtein library, which is essential for computing edit distances between strings. This library will be used to calculate the Character Error Rate (CER), a key metric for evaluating OCR quality.

### 2. Import Required Libraries

```python
from sklearn.model_selection import train_test_split
import json
import Levenshtein
import os
import pandas as pd
```

**Libraries used:**

- `sklearn.model_selection`: For splitting data into training and testing sets
- `json`: For loading the dataset metadata
- `Levenshtein`: For computing string distances and error rates
- `os`: For file path operations
- `pandas`: For data manipulation and analysis

### 3. Define Utility Functions

#### Character Error Rate (CER)

```python
def cer(prediction, target):
    distance = Levenshtein.distance(prediction, target)
    return distance / len(target)
```

**Purpose**: Measures OCR quality by computing the ratio of character-level edits needed to transform the OCR text into the ground truth.

**How it works:**

- Uses Levenshtein distance (minimum number of insertions, deletions, or substitutions)
- Normalizes by target length to get a percentage
- Lower CER = better OCR quality (0.0 = perfect match)

#### Text Preprocessing

```python
def preprocess(c):
    c = c.str.replace("'", "'", regex=False)
    c = c.str.replace("'", "'", regex=False)
    c = c.str.replace(""", '"', regex=False)
    c = c.str.replace(""", '"', regex=False)
    c = c.str.replace("—", "-", regex=False)
    c = c.str.replace(r'\s+', ' ', regex=True)
    c = c.strip()
    return c
```

**Purpose**: Standardizes text by normalizing Unicode characters and whitespace.

**Transformations:**

- Converts curly quotes to straight quotes
- Converts em-dashes to hyphens
- Collapses multiple spaces into single spaces
- Removes leading/trailing whitespace

This ensures fair comparison between OCR and ground truth text.

---

## 4. Loading the BLN600 Dataset

### Loading Document-Level Data

The code loads the full documents from the BLN600 dataset:

```python
sample_id, date, publication, ocr, gt = [], [], [], [], []

with open('data/BLN600/metadata.json', 'r') as f:
    metadata = json.load(f)
```

For each document, it:

1. Extracts the sample ID
2. Parses and formats the date (YYYYMMDD → YYYY-MM-DD)
3. Normalizes publication names (handling HTML entities like `&apos;`)
4. Reads OCR text and ground truth from separate files
5. Collapses whitespace to create continuous text

### Dataset Output: First 10 Samples

| Sample ID  | Date       | Publication             | OCR Text Preview                     | Ground Truth Preview                 |
| ---------- | ---------- | ----------------------- | ------------------------------------ | ------------------------------------ |
| 3200797029 | 1882-05-27 | Illustrated Police News | \_\_RO BBERY AT A BARONET'S...       | ROBBERY AT A BARONETS...             |
| 3200797032 | 1882-05-27 | Illustrated Police News | CHARGE OF SETTING FIRE TO A HOUSE... | CHARGE OF SETTING FIRE TO A HOUSE... |
| 3200797034 | 1882-05-27 | Illustrated Police News | SERVANTS AND THEIR SWEETHEARTS...    | SERVANTS AND THEIR SWEETHEARTS...    |

Notice the OCR errors in the first sample:

- `__RO BBERY` should be `ROBBERY`
- `BARONET'S` should be `BARONETS`

### Publication Distribution

```python
bln600['Publication'].value_counts()
```

**Output:**

- Lloyd's Illustrated Newspaper: **360 samples** (60%)
- Illustrated Police News: **212 samples** (35.3%)
- Morning Chronicle: **13 samples**
- The Era: **8 samples**
- Charter: **6 samples**
- Daily News: **1 sample**

The dataset is dominated by two main publications, representing the most common newspaper types of the era.

### Temporal Distribution

```python
((bln600['Date'].dt.year // 10) * 10).value_counts()
```

**Output (by decade):**

- 1890s: **196 samples** (32.7%)
- 1880s: **110 samples** (18.3%)
- 1870s: **94 samples** (15.7%)
- 1860s: **85 samples** (14.2%)
- 1850s: **72 samples** (12%)
- 1840s: **26 samples** (4.3%)
- 1830s: **17 samples** (2.8%)

The dataset is weighted toward later decades, likely reflecting better preservation and digitization quality.

---

## 5. Loading Sequence Pairs

### What are Sequences?

Rather than working with full documents, the research uses **sentence-level or paragraph-level sequences**. This approach:

- Provides more training examples (13,192 sequences from 600 documents)
- Allows models to focus on local context
- Enables better error analysis

### Loading Process

```python
for s in bln600['Sample ID']:
    with open(os.path.join('data/Sequences', f'{s}.txt'), 'r') as f:
        lines = f.readlines()

    ocr_text, ground_truth = '', ''
    for line in lines:
        if line.startswith('OCR Text: '):
            ocr_text = line.replace('OCR Text: ', '').strip()
        elif line.startswith('Ground Truth: '):
            ground_truth = line.replace('Ground Truth: ', '').strip()
        if ocr_text and ground_truth:
            # Save pair and reset
```

The code parses files with alternating OCR/Ground Truth lines, creating aligned pairs.

### Sequence Data Preview

**Example 1: High Error Rate (CER = 0.181818)**

- **OCR**: `__RO BBERY AT A BARONET'S.`
- **Ground Truth**: `ROBBERY AT A BARONETS.`
- Multiple character errors in the title

**Example 2: Medium Error Rate (CER = 0.095238)**

- **OCR**: `v EDWARn PRING, twenty-seven, caipentbr, was b...`
- **Ground Truth**: `EDWARD PRING, twenty-seven, carpenter, was bro...`
- Errors: missing 'E', lowercase 'n', 'caipentbr' → 'carpenter'

**Example 3: Low Error Rate (CER = 0.020979)**

- **OCR**: `Chief Inspector Phillips said there were a num...`
- **Ground Truth**: `Chief Inspector Phillips said there were a num...`
- Very minor differences

**Example 4: Perfect Match (CER = 0.000000)**

- Both OCR and Ground Truth are identical

### Overall Sequence Statistics

```python
seq['CER'].describe()
```

**Output (13,192 sequences):**

- **Mean CER**: 0.077 (7.7% character error rate)
- **Standard Deviation**: 0.122
- **Minimum**: 0.000 (perfect OCR)
- **25th percentile**: 0.014 (1.4% errors)
- **Median**: 0.038 (3.8% errors)
- **75th percentile**: 0.090 (9% errors)
- **Maximum**: 2.000 (200% - more errors than original length)

**Interpretation**:

- Half of the sequences have less than 4% character errors
- 75% have less than 9% errors
- Some sequences are extremely corrupted (CER > 100%)
- This variability makes the correction task challenging but realistic

---

## 6. Train/Test Split

### Splitting Strategy

```python
train_ids, test_ids = train_test_split(
    seq['Sample ID'].unique(),
    test_size=0.2,
    random_state=600
)
```

**Key decisions:**

- **Document-level split**: Ensures no data leakage (sequences from the same document stay together)
- **80/20 split**: 480 documents for training, 120 for testing
- **Random state 600**: Ensures reproducibility

### Training Set

**Size**: 10,400 sequences from 480 documents

**CER Statistics:**

- Mean: 0.075 (7.5%)
- Median: 0.038 (3.8%)
- Range: 0.000 to 2.000

### Test Set

**Size**: 2,792 sequences from 120 documents

**CER Statistics:**

- Mean: 0.084 (8.4%)
- Median: 0.038 (3.8%)
- Range: 0.000 to 1.700

**Note**: The test set has a slightly higher mean CER (8.4% vs 7.5%), suggesting it may contain slightly more challenging examples. However, the median is identical, indicating similar distributions overall.

---

## 7. Data Export

```python
train.to_csv('data/train.csv', index=False)
test.to_csv('data/test.csv', index=False)
```

The processed datasets are saved as CSV files containing:

- Sample ID (document identifier)
- Date (publication date)
- Publication (newspaper name)
- OCR Text (input with errors)
- Ground Truth (target for correction)
- CER (baseline error rate)

These CSV files can now be used to:

1. **Train** sequence-to-sequence models (e.g., BART, T5, GPT)
2. **Fine-tune** LLMs for OCR correction
3. **Evaluate** model performance by comparing predictions to ground truth
4. **Analyze** error patterns and model improvements

---

## Research Applications

This dataset preparation enables several research directions:

### 1. **Supervised Fine-Tuning**

Train encoder-decoder models to learn the mapping:

```
OCR Text → Corrected Text
```

### 2. **Few-Shot Learning**

Test whether modern LLMs can correct OCR with minimal examples, using the test set for evaluation.

### 3. **Error Analysis**

Study common OCR error patterns:

- Character substitutions (n → u, m → in)
- Missing spaces or merged words
- Special character corruption
- Case errors

### 4. **Domain Adaptation**

Investigate how models handle:

- Different time periods (1830s vs 1890s)
- Different publications (sensational vs formal)
- Varying error rates (clean vs corrupted)

### 5. **Metrics Development**

Beyond CER, researchers can measure:

- Word Error Rate (WER)
- Semantic preservation
- Historical language authenticity

---

## Key Insights from the Data

1. **Variable Quality**: OCR quality varies significantly (0% to 200% error), requiring robust correction methods.

2. **Historical Language**: The text uses 19th-century British English with period-specific vocabulary and spelling.

3. **Scalability**: With 13,192 training sequences, this dataset is suitable for fine-tuning modern transformer models.

4. **Realistic Challenge**: The 7.7% average CER represents real-world digitization quality, neither too easy nor impossibly difficult.

5. **Balanced Split**: The train/test split maintains similar error distributions, ensuring fair evaluation.

---

## Conclusion

This Jupyter notebook demonstrates a complete data preparation pipeline for OCR post-correction research. By:

1. Loading and exploring the BLN600 dataset
2. Computing baseline error metrics
3. Creating sequence-level training examples
4. Performing document-level train/test splits
5. Exporting processed data

The resulting datasets enable systematic research into leveraging LLMs for historical document correction, with potential applications in digital humanities, archival science, and cultural preservation.

The code is well-structured, reproducible, and provides clear insights into both the data quality and the research task complexity.
