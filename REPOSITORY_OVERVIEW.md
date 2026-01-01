# Repository Overview: LLMs for Post-OCR Correction

This repository implements the research presented in the paper **"Leveraging LLMs for Post-OCR Correction of Historical Newspapers"** (LT4HALA @ LREC-COLING-2024). The project demonstrates how Large Language Models can be fine-tuned to automatically correct OCR errors in 19th-century British newspaper texts.

**Paper**: [ACL Anthology](https://aclanthology.org/2024.lt4hala-1.14/)  
**Dataset**: [BLN600 on Figshare](https://doi.org/10.15131/shef.data.25439023)  
**Models**: [HuggingFace - pykale](https://huggingface.co/pykale)

---

## Core Files

### 📓 `bln600.ipynb`

**Purpose**: Dataset preparation and exploratory data analysis

**What it does:**

- Loads the BLN600 dataset (600 historical newspaper documents)
- Parses metadata (publication names, dates, sample IDs)
- Loads document-level OCR text and ground truth pairs
- Extracts 13,192 sentence-level sequence pairs from the 600 documents
- Calculates Character Error Rate (CER) for each sequence
- Performs stratified train/test split (80/20) at document level
- Exports processed data to `data/train.csv` and `data/test.csv`

**Key Statistics:**

- Training set: 10,400 sequences (mean CER: 7.5%)
- Test set: 2,792 sequences (mean CER: 8.4%)
- Overall CER: 7.7% (ranges from 0% to 200%)

**Usage:** Run all cells to prepare the dataset for model training.

---

### 🤖 `bart.py`

**Purpose**: Fine-tuning BART models for OCR correction

**What it does:**

- Fine-tunes Facebook's BART (Bidirectional and Auto-Regressive Transformers) for sequence-to-sequence OCR correction
- Supports `bart-base` (140M parameters) and `bart-large` (400M parameters)
- Uses encoder-decoder architecture to map OCR text → corrected text
- Loads training hyperparameters from `config.yaml`
- Trains on CSV data with 'OCR Text' (input) and 'Ground Truth' (target) columns
- Saves fine-tuned model to `model/{model-name}-ocr/`

**Usage:**

```bash
python bart.py --model bart-base --config config.yaml --data data/train.csv
python bart.py --model bart-large --config config.yaml --data data/train.csv
```

**Technical details:**

- 5 epochs training
- Batch size: 16
- Learning rate: 2e-5
- Max sequence length: 1024 tokens
- FP16 mixed precision training

---

### 🦙 `llama-2.py`

**Purpose**: Instruction-tuning Llama 2 models for OCR correction

**What it does:**

- Fine-tunes Meta's Llama 2 models using instruction-following approach
- Supports `llama-2-7b`, `llama-2-13b`, and `llama-2-70b`
- Uses QLoRA (Quantized Low-Rank Adaptation) for memory-efficient training
- Formats data as instruction-response pairs with prompt template
- Applies 4-bit quantization to reduce memory footprint
- Saves adapter weights to `model/{model-name}-ocr/`

**Prompt Template:**

```
### Instruction:
Fix the OCR errors in the provided text.

### Input:
{OCR Text}

### Response:
{Ground Truth}
```

**Usage:**

```bash
python llama-2.py --model llama-2-7b --config config.yaml --data data/train.csv
python llama-2.py --model llama-2-13b --config config.yaml --data data/train.csv
```

**Technical details:**

- 5 epochs training
- Batch size: 8 with gradient accumulation (effective batch size: 16)
- Learning rate: 2e-4
- LoRA rank: 64, alpha: 16
- 4-bit NF4 quantization with double quantization
- Paged AdamW optimizer

---

### 📊 `results.ipynb`

**Purpose**: Generate corrections and evaluate model performance

**What it does:**

- Loads fine-tuned models from HuggingFace or local directories
- Generates post-OCR corrections on the test set
- Calculates evaluation metrics (CER before/after correction)
- Computes CER reduction percentage
- Exports results to `results/*.csv` files
- Provides qualitative analysis of corrections

**Evaluation metrics:**

- `old_CER`: Original OCR character error rate
- `new_CER`: Post-correction character error rate
- `CER_reduction`: Percentage improvement

**Usage:** Run cells to evaluate specific models (BART-base, BART-large, Llama 2-7b, Llama 2-13b)

---

### ⚙️ `config.yaml`

**Purpose**: Centralized training hyperparameters

**What it does:**

- Stores hyperparameters for BART and Llama 2 training
- Separates configuration from code for easy experimentation
- Contains settings for batch size, learning rate, epochs, optimization, etc.

**Structure:**

```yaml
bart:
  num_train_epochs: 5
  per_device_train_batch_size: 16
  learning_rate: 2e-5
  ...

llama-2:
  num_train_epochs: 5
  per_device_train_batch_size: 8
  learning_rate: 2e-4
  ...
```

---

### 📦 `requirements.txt`

**Purpose**: Python dependencies

**Key packages:**

- `torch==2.3.1` - PyTorch deep learning framework
- `transformers==4.41.2` - HuggingFace model library
- `datasets==2.20.0` - Dataset loading and processing
- `peft==0.11.1` - Parameter-Efficient Fine-Tuning (LoRA)
- `trl==0.9.4` - Transformer Reinforcement Learning (for instruction tuning)
- `bitsandbytes==0.43.1` - Quantization library
- `levenshtein` - String distance calculations
- `pandas`, `scikit-learn`, `pyyaml` - Data processing utilities

**Installation:**

```bash
pip install -r requirements.txt
```

---

### 📖 `README.md`

**Purpose**: Repository documentation and quick start guide

**Contents:**

- Paper citation and links
- Quick usage instructions
- Command-line examples for training
- Links to dataset and pre-trained models
- BibTeX citation

---

### 📄 `bln600_explanation.md`

**Purpose**: Detailed explanation of the dataset preparation notebook

**Contents:**

- Overview of the LT4HALA 2024 research paper
- Background on OCR errors in historical documents
- Step-by-step walkthrough of `bln600.ipynb`
- Explanation of dataset statistics and splits
- Research applications and use cases

---

## Data Directory (`data/`)

### 📁 `BLN600/` - The Complete Dataset

The BLN600 dataset is a parallel corpus of 19th-century British newspaper texts with both OCR and human-corrected versions. It focuses on crime-related articles from multiple publications spanning 1830-1899.

**Access**: Download from [Figshare DOI: 10.15131/shef.data.25439023](https://doi.org/10.15131/shef.data.25439023)  
**Password**: `BLN600` (ZIP is password-protected to discourage automated scraping)  
**License**: CC BY-NC-ND 4.0 (non-commercial use only)

#### Directory Structure:

#### 📂 `Images/` (600 files)

**Purpose**: Original scanned newspaper article images

**Contents:**

- 600 cropped article images from British Library Newspapers
- Mixed formats: **546 TIFF** files + **54 JPEG** files
- Indexed by GALE document ID (e.g., `3200797029.tif`)
- Images show original 19th-century typography, print quality variations, and degradation

**Usage:**

- Visual reference for understanding OCR challenges
- Training data for OCR systems (not used in this LLM project)
- Quality assessment and error analysis

**Characteristics:**

- Variable image quality (aged paper, print degradation)
- Gothic/Victorian fonts challenging for OCR
- Some images have background noise, faded text, or printing artifacts

---

#### 📂 `OCR Text/` (600 files)

**Purpose**: Machine-generated transcriptions from GALE's OCR system

**Contents:**

- 600 `.txt` files with OCR output (one per image)
- Indexed by document ID matching the images
- Raw OCR output with **no manual correction**
- Average Character Error Rate (CER): ~7.7%

**File Format:**

- Plain text, continuous (no line breaks in original)
- May contain various OCR errors:
  - Character substitutions: `n` → `u`, `m` → `in`, `cl` → `d`
  - Missing spaces: `pertyofSir` instead of `perty of Sir`
  - Extra characters: `bro1ught` instead of `brought`
  - Symbol corruption: `£` → `�`, `&` → special characters
  - Case errors: random capitalization
  - Word merging/splitting

**Example (from `3200797029.txt`):**

```
__RO BBERY AT A BARONET'S. v EDWARn PRING, twenty-seven, caipentbr,
was bro1ught up on remand at the Greenwich Police-court, charged with
stealing jewellery to the Value of �100, the pro- pertyofSirRobert
Cunliffe, Bart.,2,L1P., of37 Lot ndes- street, Beigravia.
```

**Common Error Patterns:**

- `__RO BBERY` → should be `ROBBERY`
- `EDWARn` → should be `EDWARD`
- `caipentbr` → should be `carpenter`
- `bro1ught` → should be `brought`
- `�100` → should be `£100`
- `pertyofSir` → should be `perty of Sir`

**Usage:**

- Input (source) text for post-OCR correction models
- Baseline for measuring correction quality

---

#### 📂 `Ground Truth/` (600 files)

**Purpose**: Human-corrected, gold-standard transcriptions

**Contents:**

- 600 `.txt` files with manually corrected text
- Indexed by document ID (matching OCR and images)
- High-quality human transcription with multiple error-checking passes
- Claims high (but not 100%) accuracy

**File Format:**

- Plain text with proper formatting
- Line breaks for readability
- Corrected spelling, punctuation, and spacing
- Proper Unicode characters (£, —, etc.)

**Example (from `3200797029.txt`):**

```
ROBBERY AT A BARONETS.

EDWARD PRING, twenty-seven, carpenter, was brought up on remand at the
Greenwich Police-court, charged with stealing jewellery to the value of
£100, the property of Sir Robert Cunliffe, Bart., M.P., of 37 Lowndes
street, Belgravia.
```

**Quality Assurance:**

- Multiple correction passes performed
- Image comparison for verification
- Error detection algorithms applied
- Not 100% perfect, but highly accurate

**Usage:**

- Target (reference) text for training correction models
- Gold standard for evaluation metrics
- Ground truth for computing CER/WER

---

#### 📄 `metadata.json`

**Purpose**: Structured document information for all 600 samples

**Structure:**

```json
[
  {
    "doc_id": "BA3200797029",
    "short_id": "3200797029",
    "date": "18820527",
    "publication": "The Illustrated Police News etc",
    "article_count": 1,
    "non_crime_count": 0
  },
  ...
]
```

**Fields:**

- **`doc_id`**: Full GALE document ID with collection prefix (e.g., `BA3200797029`)
  - Required for searching on British Library Newspapers platform
  - Format: `[Collection ID][Document Number]`
- **`short_id`**: Short document ID without prefix (e.g., `3200797029`)
  - Used for file naming throughout the dataset
  - Matches filenames in Images/, OCR Text/, Ground Truth/
- **`date`**: Publication date in `YYYYMMDD` format (e.g., `18820527` = May 27, 1882)
- **`publication`**: Original publication name (with HTML entities like `&apos;`)
- **`article_count`**: Number of articles in this sample (usually 1)
- **`non_crime_count`**: Count of non-crime-related content

**Publications Represented:**

1. Lloyd's Weekly London Newspaper / Lloyd's Weekly Newspaper (360 samples)
2. The Illustrated Police News etc (212 samples)
3. The Morning Chronicle (13 samples)
4. The Era (8 samples)
5. The Charter (6 samples)
6. Daily News (1 sample)

**Usage:**

- Loading and organizing dataset by publication or date
- Filtering samples by time period or source
- Linking document IDs to file names

---

#### 📄 `LICENSE` and `readme.md`

Documentation files explaining terms of use, access rights, and dataset details.

---

### 📁 `Sequences/` - Sentence-Level Pairs

**Purpose**: Breaking documents into smaller, aligned sequence pairs for fine-grained training

**Why Sequences?**
While BLN600 provides 600 document-level texts, training on full documents has limitations:

- Documents are variable length (some very long)
- Hard to fit in model context windows
- Provides only 600 training examples
- Difficult to isolate specific error patterns

**Solution**: Extract sentence/paragraph-level sequences, creating **13,192 training examples** from 600 documents.

#### Directory Structure:

- **600 `.txt` files** (one per document)
- Named by document ID (e.g., `3200797029.txt`)
- Contains multiple OCR/Ground Truth pairs per file

#### File Format:

Alternating lines with `OCR Text:` and `Ground Truth:` prefixes, separated by blank lines:

```
OCR Text: __RO BBERY AT A BARONET'S.
Ground Truth: ROBBERY AT A BARONETS.

OCR Text: v EDWARn PRING, twenty-seven, caipentbr, was bro1ught up...
Ground Truth: EDWARD PRING, twenty-seven, carpenter, was brought up...

OCR Text: Chief Inspector Phillips said there were a number of cbarges...
Ground Truth: Chief Inspector Phillips said there were a number of charges...
```

#### Parsing Logic:

The `bln600.ipynb` notebook reads these files with:

```python
for line in lines:
    if line.startswith('OCR Text: '):
        ocr_text = extract_text(line)
    elif line.startswith('Ground Truth: '):
        ground_truth = extract_text(line)
        # Save the pair
```

#### Sequence Characteristics:

- **Length**: Typically 1-3 sentences (50-300 characters)
- **Granularity**: Sentence or paragraph-level
- **Alignment**: Perfect 1-to-1 OCR/Ground Truth matching
- **Distribution**:
  - Shortest sequences: Single words/titles (e.g., `__RO BBERY AT A BARONET'S.`)
  - Longest sequences: Multi-sentence paragraphs
  - Average: ~2 sentences per sequence

#### Error Rate Distribution:

- **Perfect matches** (CER = 0.0): ~2,000+ sequences
- **Low errors** (CER < 0.05): ~50% of sequences
- **Medium errors** (0.05 ≤ CER < 0.15): ~35% of sequences
- **High errors** (CER ≥ 0.15): ~15% of sequences
- **Extremely corrupted** (CER > 1.0): <1% of sequences

#### Usage:

- **Input** for `bln600.ipynb` preprocessing
- Provides manageable training examples
- Enables better model convergence (more examples, shorter sequences)
- Allows fine-grained error analysis

---

### 📄 `train.csv` - Training Dataset

**Generated by**: `bln600.ipynb` (cell 14)  
**Size**: 10,400 sequence pairs from 480 documents  
**Purpose**: Fine-tuning BART and Llama 2 models

#### Columns:

1. **Sample ID** (`int`): Document identifier (e.g., `3200797029`)
2. **Date** (`datetime`): Publication date (e.g., `1882-05-27`)
3. **Publication** (`str`): Newspaper name (e.g., `Illustrated Police News`)
4. **OCR Text** (`str`): Input text with errors (preprocessed)
5. **Ground Truth** (`str`): Target corrected text (preprocessed)
6. **CER** (`float`): Character Error Rate (0.0 to 2.0)

#### Preprocessing Applied:

- Unicode normalization (curly quotes → straight quotes)
- Whitespace collapsing (multiple spaces → single space)
- Em-dash conversion (— → -)
- Stripping leading/trailing whitespace

#### Statistics:

- **Mean CER**: 0.075 (7.5% character errors)
- **Median CER**: 0.038 (3.8% errors)
- **Std Dev**: 0.118
- **Range**: 0.000 (perfect) to 2.000 (200% errors)

#### Example Rows:

| Sample ID  | Date       | Publication             | OCR Text                                   | Ground Truth                             | CER      |
| ---------- | ---------- | ----------------------- | ------------------------------------------ | ---------------------------------------- | -------- |
| 3200797029 | 1882-05-27 | Illustrated Police News | \_\_RO BBERY AT A BARONET'S.               | ROBBERY AT A BARONETS.                   | 0.181818 |
| 3200797029 | 1882-05-27 | Illustrated Police News | v EDWARn PRING, twenty-seven, caipentbr... | EDWARD PRING, twenty-seven, carpenter... | 0.095238 |

#### Usage:

```python
# BART training
python bart.py --model bart-base --config config.yaml --data data/train.csv

# Llama 2 training
python llama-2.py --model llama-2-7b --config config.yaml --data data/train.csv
```

#### Distribution:

- **By Publication**:
  - Lloyd's Illustrated Newspaper: ~59%
  - Illustrated Police News: ~36%
  - Others: ~5%
- **By Decade**:
  - 1890s: 33%, 1880s: 18%, 1870s: 16%, 1860s: 14%, 1850s: 12%, 1840s: 4%, 1830s: 3%

---

### 📄 `test.csv` - Test Dataset

**Generated by**: `bln600.ipynb` (cell 16)  
**Size**: 2,792 sequence pairs from 120 documents  
**Purpose**: Evaluating model performance (unseen data)

#### Columns:

Same as `train.csv`: Sample ID, Date, Publication, OCR Text, Ground Truth, CER

#### Statistics:

- **Mean CER**: 0.084 (8.4% character errors) - slightly higher than train
- **Median CER**: 0.038 (3.8% errors) - same as train
- **Std Dev**: 0.135
- **Range**: 0.000 to 1.700

#### Example Rows:

| Sample ID  | Date       | Publication             | OCR Text                                     | Ground Truth                                 | CER      |
| ---------- | ---------- | ----------------------- | -------------------------------------------- | -------------------------------------------- | -------- |
| 3200797032 | 1882-05-27 | Illustrated Police News | CHARGE OF SETTING FIRE TO A HOUSE.           | CHARGE OF SETTING FIRE TO A HOUSE.           | 0.000000 |
| 3200797032 | 1882-05-27 | Illustrated Police News | AT the Thames police-eourt, Charles Mawzi... | AT the Thames police-court, Charles Mawzi... | 0.019737 |

#### Key Characteristics:

- **No document overlap** with training set (document-level split ensures no leakage)
- **Representative distribution**: Similar CER and publication distributions to train set
- **Challenging examples**: Slightly higher mean CER suggests some difficult cases
- **20% of data**: Standard test split ratio

#### Usage:

```python
# Load in results.ipynb for evaluation
test = pd.read_csv('data/test.csv')

# Generate corrections
predictions = model.generate(test['OCR Text'])

# Compute metrics
new_cer = compute_cer(predictions, test['Ground Truth'])
improvement = (test['CER'] - new_cer) / test['CER'] * 100
```

---

## Dataset Workflow Summary

```
┌─────────────────────────────────────────────────────────────┐
│  BLN600/ (Download from Figshare)                           │
│  ├── Images/ (600 scanned articles)                         │
│  ├── OCR Text/ (600 machine transcriptions)                 │
│  ├── Ground Truth/ (600 human corrections)                  │
│  └── metadata.json (document information)                   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  Sequences/ (Manual sentence-level extraction)              │
│  └── 600 files with OCR/GT pairs                           │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  bln600.ipynb (Processing notebook)                         │
│  ├── Loads 600 documents                                    │
│  ├── Parses 13,192 sequence pairs                          │
│  ├── Applies preprocessing                                  │
│  ├── Computes CER for each pair                            │
│  └── Performs 80/20 train/test split                       │
└─────────────────────────────────────────────────────────────┘
                            ↓
        ┌───────────────────┴───────────────────┐
        ↓                                       ↓
┌──────────────────┐                  ┌──────────────────┐
│  train.csv       │                  │  test.csv        │
│  10,400 pairs    │                  │  2,792 pairs     │
│  480 documents   │                  │  120 documents   │
└──────────────────┘                  └──────────────────┘
        ↓                                       ↓
┌──────────────────┐                  ┌──────────────────┐
│  Model Training  │                  │  Evaluation      │
│  (BART/Llama 2)  │                  │  (results.ipynb) │
└──────────────────┘                  └──────────────────┘
```

---

## Data Quality and Considerations

### Strengths:

✅ **High-quality ground truth** with multiple verification passes  
✅ **Realistic OCR errors** from actual 19th-century digitization  
✅ **Diverse sources** (7 publications across 7 decades)  
✅ **Balanced difficulty** (mean CER 7.7%, not too easy or impossible)  
✅ **Document-level split** prevents data leakage  
✅ **Rich metadata** for filtering and analysis

### Limitations:

⚠️ **Domain-specific**: Crime news articles only  
⚠️ **Limited languages**: British English only  
⚠️ **Historical language**: 19th-century vocabulary and spelling  
⚠️ **Imbalanced publications**: Dominated by Lloyd's and IPN  
⚠️ **Variable sequence length**: Some very short, some very long  
⚠️ **Not 100% perfect ground truth**: May contain rare errors

### Recommendations:

- Use both document-level and sequence-level data depending on task
- Consider filtering by CER range for curriculum learning
- Stratify by publication or decade for domain adaptation studies
- Inspect extreme CER cases (>1.0) manually before training
- Report results separately by publication/time period for detailed analysis

---

## Results Directory (`results/`)

Contains model predictions and evaluation metrics:

### `bart-base.csv`

- Corrections from BART-base model
- Includes old CER, new CER, and CER reduction columns

### `bart-large.csv`

- Corrections from BART-large model
- Generally better performance than bart-base

### `llama-2-7b.csv`

- Corrections from instruction-tuned Llama 2 7B model
- Demonstrates instruction-following approach

### `llama-2-13b.csv`

- Corrections from larger Llama 2 13B model
- Higher capacity may improve correction quality

---

## Workflow

### 1. Dataset Preparation

```bash
# Download BLN600 from https://doi.org/10.15131/shef.data.25439023
# Unzip to data/BLN600/ (password: BLN600)
# Unzip Sequences.zip to data/Sequences/

# Run bln600.ipynb to create train.csv and test.csv
```

### 2. Model Training

```bash
# Train BART models
python bart.py --model bart-base --config config.yaml --data data/train.csv
python bart.py --model bart-large --config config.yaml --data data/train.csv

# Train Llama 2 models (requires GPU with sufficient memory)
python llama-2.py --model llama-2-7b --config config.yaml --data data/train.csv
python llama-2.py --model llama-2-13b --config config.yaml --data data/train.csv
```

### 3. Evaluation

```bash
# Run results.ipynb to generate corrections and compute metrics
# Results will be saved to results/ directory
```

---

## Model Architectures

### BART (Encoder-Decoder)

- **Approach**: Sequence-to-sequence translation
- **Input**: Full OCR text sequence
- **Output**: Corrected text sequence
- **Advantage**: Specifically designed for text generation tasks
- **Training**: Standard supervised fine-tuning

### Llama 2 (Decoder-only)

- **Approach**: Instruction following with prompt template
- **Input**: Formatted prompt with instruction + OCR text
- **Output**: Generates corrected text as response
- **Advantage**: Leverages general language understanding
- **Training**: Supervised fine-tuning with QLoRA for efficiency

---

## Key Contributions

1. **Prompt-based Approach**: Demonstrates instruction-tuning for OCR correction
2. **Multiple Architectures**: Compares encoder-decoder (BART) vs decoder-only (Llama 2)
3. **Efficient Training**: Uses QLoRA for training large models on consumer hardware
4. **Reproducible Pipeline**: Complete code from data prep to evaluation
5. **Public Resources**: Released dataset, code, and pre-trained models

---

## Hardware Requirements

### Minimum (for BART-base, Llama 2-7b with QLoRA):

- GPU: 16GB VRAM (e.g., RTX 4060 Ti, Tesla T4)
- RAM: 32GB system memory
- Storage: 50GB for datasets and models

### Recommended (for BART-large, Llama 2-13b):

- GPU: 24GB VRAM (e.g., RTX 3090, RTX 4090, A5000)
- RAM: 64GB system memory
- Storage: 100GB

### For Llama 2-70b:

- Multiple GPUs with 80GB total VRAM recommended
- Or cloud instances with A100 GPUs

---

## Citation

```bibtex
@inproceedings{thomas-etal-2024-leveraging,
    title = "Leveraging {LLM}s for Post-{OCR} Correction of Historical Newspapers",
    author = "Thomas, Alan and Gaizauskas, Robert and Lu, Haiping",
    booktitle = "Proceedings of the Third Workshop on Language Technologies for Historical and Ancient Languages (LT4HALA) @ LREC-COLING-2024",
    year = "2024",
    pages = "116--121",
    url = "https://aclanthology.org/2024.lt4hala-1.14"
}
```

---

## License

**Code**: Check LICENSE file in repository  
**BLN600 Dataset**: CC BY-NC-ND 4.0 (non-commercial use only)

---

## Related Resources

- **Dataset Paper**: [BLN600: A Parallel Corpus of Machine/Human Transcribed Nineteenth Century Newspaper Texts](https://aclanthology.org/2024.lrec-main.219/)
- **Pre-trained Models**: [HuggingFace - pykale](https://huggingface.co/pykale)
- **Workshop**: [LT4HALA 2024](https://lrec-coling-2024.org/)
