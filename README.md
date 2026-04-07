# 🍺 product-classification-beverages

> A 3-stage NLP pipeline to automatically classify free-text product names into beverage categories — built for unstructured catalogs at production scale.

Hospitality and food & beverage businesses accumulate thousands of product entries created by different operators with no naming standard. "Heineken 600ml", "heine lt", "CERVEJA HNK" and "HK long neck" can all refer to the same product. This pipeline turns that noise into structured, queryable categories.

---

## Why this exists

Product catalogs in F&B are chaotic. Operators type product names freely — abbreviations, typos, mixed languages, brand fragments, size codes. A menu can have 500+ entries with zero consistency.

Downstream analytics — consumption reports, inventory forecasting, recommendation systems, margin analysis — all require structured product data. Manual tagging doesn't scale.

This pipeline was built to answer: **can we classify thousands of unstructured product names into beverage categories automatically, with high confidence?**

The answer is yes, using a cascade of three ML models where each stage narrows the problem.

---

## What it solves

| Problem | How this pipeline addresses it |
|---|---|
| Unstructured free-text product names | TF-IDF vectorization after normalization (lowercase, accent removal, special char stripping) |
| Most products are NOT beverages | Stage 1 OneClassSVM filters non-beverages before any classification |
| Binary subtype split (alcoholic vs non-alcoholic) | Stage 2 CatBoost binary classifier |
| Multi-label category assignment | Stage 3 returns top-3 categories above a confidence threshold |
| Brand detection across thousands of products | Fuzzy matching via rapidfuzz against a brand catalog |
| Ambiguous or low-confidence products | Confidence threshold (0.20) — products below it receive no category rather than a wrong one |

---

## Use cases

- **F&B venues** — auto-categorize entire menus for consumption analytics and margin reporting
- **Marketplaces** — standardize product listings from multiple sellers into a unified taxonomy
- **Distributors** — classify incoming SKUs from supplier feeds with inconsistent naming
- **ERP systems** — enrich product master data with structured category and brand fields
- **Recommendation engines** — enable category-based recommendations without manual tagging
- **Inventory systems** — group products by category for reorder and demand forecasting

---

## Pipeline architecture

The classification runs in three sequential stages. Each stage uses its own TF-IDF vectorizer and model, both versioned separately in MLflow.

```
Raw product name
      │
      ▼
 [Normalization]
 lowercase · accent removal · special chars · single-letter words
      │
      ▼
 [Stage 1: Outlier Detection]
 OneClassSVM + TF-IDF
 → is_beverage: 0 (skip) or 1 (continue)
      │
      ▼
 [Stage 2: Type Classification]
 CatBoostClassifier + TF-IDF
 → product_group: Alcoholic / Non-Alcoholic
      │
      ▼
 [Stage 3: Category Classification]
 CatBoostClassifier + TF-IDF (predict_proba)
 → product_category (top-1)
 → product_category_2 (if confidence > 0.20)
 → product_category_3 (if confidence > 0.20)
      │
      ▼
 [Brand Matching]
 NLTK tokenization + rapidfuzz fuzzy match
 → product_brand
 → product_brand_full (all detected brands)
```

---

## Feature engineering

**Text normalization** (applied before all stages):
- Remove accents and convert to lowercase
- Strip special characters (keep only alphanumeric)
- Remove single-letter tokens
- Result: "Heineken 600ml" → "heineken 600ml" → "heineken 600"

**TF-IDF vectorization** (fitted independently per stage):
Each stage has its own vectorizer fitted on stage-specific training data — the vocabulary for beverage detection differs from the vocabulary for category classification.

**Brand matching** (post-classification):
- Tokenize product names with NLTK (Portuguese tokenizer)
- Remove stopwords
- Apply `rapidfuzz.cdist` with `token_sort_ratio` against brand catalog
- Score threshold: 80 — matches below this are discarded
- Returns primary brand + full list of all brands detected in the product name

---

## Model details

### Stage 1 — Beverage Detection
- **Algorithm:** OneClassSVM (RBF kernel, nu=0.1)
- **Training data:** beverage product names only
- **Output:** 1 (beverage) or 0 (not a beverage)
- **Why OneClassSVM:** The model learns the "shape" of beverage names without needing negative examples. Products outside this shape are classified as non-beverages.

### Stage 2 — Type Classification
- **Algorithm:** CatBoostClassifier
- **Classes:** Alcoholic / Non-Alcoholic
- **Training:** balanced class weights, early stopping with validation set
- **Metrics tracked:** precision, recall, F1, accuracy (weighted and macro)

### Stage 3 — Category Classification
- **Algorithm:** CatBoostClassifier (multi-class with `predict_proba`)
- **Output:** up to 3 categories per product, sorted by confidence
- **Confidence threshold:** 0.20 (configurable)
- **Why top-3:** a product can legitimately belong to multiple categories (e.g., a craft beer sampler is both "Beer" and "Craft")

---

## Tunable parameters

```python
CONFIDENCE_THRESHOLD = 0.20    # Min confidence to assign a category (Stage 3)
MAX_CATEGORIES = 3             # Max categories returned per product
BRAND_MATCH_THRESHOLD = 80     # Min fuzzy match score for brand detection (0–100)

# Stage 1
SVM_NU = 0.1                   # Controls outlier sensitivity (lower = stricter)
SVM_KERNEL = "rbf"

# Stage 2 & 3
ITERATIONS = 5000              # CatBoost iterations
LEARNING_RATE = 0.1
EARLY_STOPPING_ROUNDS = 100
```

---

## Input schema

```
product_id    string    Unique product identifier
product_name  string    Raw free-text product name (as entered by operator)
```

Optional (for training with ground truth):
```
sku_category  string    True category label
sub_group     string    True type label (Alcoholic / Non-Alcoholic)
brand         string    True brand label
```

---

## Output schema

```
product_id          string    Product identifier
is_beverage         int       1 if beverage, 0 otherwise
product_group       string    Alcoholic / Non-Alcoholic
product_category    string    Primary category (highest confidence)
product_category_2  string    Second category (if confidence > threshold)
product_category_3  string    Third category (if confidence > threshold)
product_brand       string    Primary brand detected
product_brand_full  list      All brands detected in the product name
```

---

## Quick start

```python
from src.pipeline import classify_products

products = [
    {"product_id": "001", "product_name": "Heineken 600ml"},
    {"product_id": "002", "product_name": "Suco de laranja natural"},
    {"product_id": "003", "product_name": "taxa de servico"},
    {"product_id": "004", "product_name": "Jack Daniels 750ml"},
]

results = classify_products(products)
# product_id | is_beverage | product_group | product_category | product_brand
# 001        | 1           | Alcoholic     | Beer             | Heineken
# 002        | 1           | Non-Alcoholic | Juice            | None
# 003        | 0           | None          | None             | None
# 004        | 1           | Alcoholic     | Whiskey          | Jack Daniels
```

---

## Project structure

```
product-classification-beverages/
├── README.md
├── requirements.txt
├── src/
│   ├── pipeline.py         ← End-to-end 3-stage inference
│   ├── normalization.py    ← Text normalization utilities
│   ├── brand_matching.py   ← Fuzzy brand detection (rapidfuzz)
│   ├── training.py         ← Training for each stage
│   └── utils.py            ← Shared helpers
├── examples/
│   ├── example_usage.py
│   └── sample_catalog.csv
└── docs/
    ├── category_taxonomy.md
    └── tuning_guide.md
```

---

## Production-validated insights

- **Normalization is the most impactful step** — the same product name with and without accents, different capitalizations, and size codes would be treated as different tokens without normalization. Fixing this before vectorization improved Stage 1 precision significantly.
- **Stage 1 acts as a free filter** — roughly 30-40% of typical F&B catalogs are non-beverage items (food, services, packaging). Filtering them before Stage 2/3 reduces noise and speeds up classification.
- **Confidence threshold at 0.20 beats argmax** — returning only the top-1 category (argmax) missed valid secondary categories. Threshold at 0.20 captured meaningful additional categories without introducing noise.
- **Brand detection via fuzzy matching outperforms exact match** — brand names appear in dozens of variations in free-text catalogs. A threshold of 80 on `token_sort_ratio` captured these variants reliably.

---

## Requirements

```
catboost>=1.2
scikit-learn>=1.3
nltk>=3.8
rapidfuzz>=3.0
pandas>=2.0
numpy>=1.26
mlflow>=2.9
```

---

## License

MIT
