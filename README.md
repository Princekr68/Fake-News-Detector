# Fake-News-Detector
An AI-powered Fake News Detection System using Machine Learning, Deep Learning, NLP, and real-time news verification with Dataset and Live Search modes.

<div align="center">

# 🛡️ FAKE NEWS DETECTOR

### AI-Powered Intelligent News Verification System

**Machine Learning · Deep Learning · Natural Language Processing · Real-Time Verification**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)

![Machine Learning](https://img.shields.io/badge/Machine_Learning-2563EB?style=flat-square)
![Deep Learning](https://img.shields.io/badge/Deep_Learning-7C3AED?style=flat-square)
![NLP](https://img.shields.io/badge/NLP-0891B2?style=flat-square)
![Live Verification](https://img.shields.io/badge/Live_Verification-16A34A?style=flat-square)
![Academic Project](https://img.shields.io/badge/Academic_Project-EA580C?style=flat-square)

---

*An intelligent hybrid system designed to combat misinformation through dataset-based classification and evidence-driven live news verification.*

</div>

## 📑 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Key Features](#4-key-features)
5. [System Architecture](#5-system-architecture)
6. [Operating Modes](#6-operating-modes)
7. [Technology Stack](#7-technology-stack)
8. [Datasets](#8-datasets)
9. [Algorithms and Techniques](#9-algorithms-and-techniques)
10. [Model Training Pipeline](#10-model-training-pipeline)
11. [Live Verification Pipeline](#11-live-verification-pipeline)
12. [Source Credibility Analysis](#12-source-credibility-analysis)
13. [Decision Making](#13-decision-making)
14. [Frontend and Backend](#14-frontend-and-backend)
15. [Project Structure](#15-project-structure)
16. [Installation and Setup](#16-installation-and-setup)
17. [API Documentation](#17-api-documentation)
18. [Testing Examples](#18-testing-examples)
19. [Model Evaluation](#19-model-evaluation)
20. [Performance Optimization](#20-performance-optimization)
21. [Security and Privacy](#21-security-and-privacy)
22. [Applications](#22-applications)
23. [Limitations](#23-limitations)
24. [Future Enhancements](#24-future-enhancements)
25. [Developer](#25-developer)

---

## 1. Project Overview

The Fake News Detector is an AI-powered news analysis and verification system developed using Machine Learning, Deep Learning, Natural Language Processing (NLP), and web-based evidence retrieval.

The system is designed to help users identify potentially misleading information by analyzing news headlines, textual claims, and supported public article URLs.

Unlike conventional fake news classifiers that depend only on previously trained datasets, this project combines two complementary approaches:

- **Dataset Mode:** Uses trained machine learning models to identify suspicious linguistic patterns and supports offline claim-evidence analysis.
- **Live Search Mode:** Retrieves relevant online information and compares the submitted claim with available evidence.

The system provides a classification result, an explanation, and supporting source information when available.

> [!IMPORTANT]
> Dataset-based classification evaluates learned textual patterns. Live Search Mode is intended for factual verification using external evidence. Neither mode guarantees absolute factual accuracy.

---

## 2. Problem Statement

The rapid growth of digital media and social networking platforms has made information accessible to millions of people.

However, these platforms also allow misleading headlines, fabricated claims, and unverified information to spread rapidly.

Traditional fake news detection systems have several limitations:

- Dependence on historical training datasets.
- Difficulty verifying newly published information.
- Limited understanding of contextual meaning.
- Lack of supporting evidence.
- Difficulty distinguishing factual errors from suspicious writing styles.
- Limited transparency in classification decisions.

This project addresses these challenges by combining machine learning classification with semantic analysis, online evidence retrieval, and source credibility assessment.

---

## 3. Project Objectives

The primary objectives of this project are:

- Develop an AI-powered misinformation detection system.
- Implement dataset-based news classification.
- Support real-time verification of textual claims.
- Retrieve relevant information from online sources.
- Compare claims and evidence using Natural Language Inference.
- Analyze the credibility of evidence sources.
- Provide understandable explanations.
- Support uncertain results when sufficient evidence is unavailable.
- Develop an interactive and user-friendly web interface.
- Build a modular and maintainable Python application.

---

## 4. Key Features

| Feature | Description |
|---|---|
| Dual Verification Modes | Dataset-based and live evidence-based verification |
| Machine Learning | TF-IDF and SVM-based textual classification |
| Deep Learning | Transformer-based semantic and inference models |
| Live Search | Online evidence retrieval through SearXNG |
| Semantic Analysis | Understands contextual relationships between texts |
| Natural Language Inference | Identifies supporting, contradictory, or neutral evidence |
| URL Analysis | Processes supported public article links |
| Source Credibility | Evaluates evidence using publisher credibility information |
| Counter-Truth | Presents corrective information when available |
| Confidence Score | Displays model or verification confidence where applicable |
| Source References | Provides links to retrieved evidence |
| Verification History | Maintains recent verification records |
| Web Interface | Interactive browser-based application |
| CLI Support | Command-line verification components |
| Fast Mode | Optimized verification workflow |
| Local Deployment | Runs on a local machine |

---

## 5. System Architecture

The project follows a modular hybrid architecture consisting of a presentation layer, application layer, verification engines, machine learning models, evidence retrieval services, and result generation components.

```mermaid
flowchart TD
    A["User Input<br/>Claim, Headline or URL"] --> B["Web Interface<br/>HTML, CSS, JavaScript"]
    B --> C["Flask Backend<br/>REST API"]
    C --> D{"Verification Mode"}

    D -->|Dataset Mode| E["Offline Verification Engine"]
    D -->|Live Search Mode| F["Live Verification Engine"]

    E --> G{"Input Type"}
    G -->|News Text| H["TF-IDF Feature Extraction"]
    H --> I["ISOT and LIAR SVM Models"]
    G -->|Claim and Evidence| J["Offline NLI Model"]

    F --> K["Claim Processing"]
    K --> L["SearXNG Search"]
    L --> M["Evidence Retrieval"]
    M --> N["Semantic Relevance Analysis"]
    N --> O["Transformer NLI"]
    O --> P["Source Credibility Assessment"]
    P --> Q["Evidence Aggregation"]

    I --> R["Decision Engine"]
    J --> R
    Q --> R

    R --> S["REAL / FAKE / UNVERIFIED"]
    S --> T["Explanation and Sources"]
    T --> U["Web Interface"]
    R -.-> V["Verification Audit History"]

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef backend fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef offline fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef live fill:#CFFAFE,stroke:#0891B2,color:#164E63
    classDef output fill:#DCFCE7,stroke:#16A34A,color:#14532D

    class A,B,U input
    class C,D,R backend
    class E,G,H,I,J offline
    class F,K,L,M,N,O,P,Q live
    class S,T,V output
```

### Architecture Layers

| Layer | Responsibility |
|---|---|
| Presentation Layer | Accepts input and displays verification results |
| Application Layer | Handles requests through Flask |
| Classification Layer | Executes trained machine learning models |
| Retrieval Layer | Searches and collects relevant online information |
| Semantic Layer | Measures contextual relevance |
| Inference Layer | Compares claims against evidence |
| Credibility Layer | Assesses the reliability of evidence sources |
| Decision Layer | Generates the final classification |
| Audit Layer | Records verification information |

---

## 6. Operating Modes

### 🔵 Mode A — Dataset-Based Verification

Dataset Mode uses locally available trained models to analyze submitted news text.

The models learn linguistic patterns from labeled datasets during training.

#### Working Process

1. The user submits a news headline or text.
2. The input is processed for feature extraction.
3. TF-IDF converts textual information into numerical features.
4. Trained SVM models analyze the features.
5. Available model margins are combined.
6. The application displays the resulting classification.

```mermaid
flowchart LR
    A["News Text"] --> B["TF-IDF"]
    B --> C["Feature Vector"]
    C --> D["ISOT SVM"]
    C --> E["LIAR SVM"]
    D --> F["Score Aggregation"]
    E --> F
    F --> G["Classification"]

    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef purple fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef green fill:#DCFCE7,stroke:#16A34A,color:#14532D

    class A,B,C blue
    class D,E,F purple
    class G green
```

Dataset Mode also supports offline Natural Language Inference when a claim and evidence are provided in the following format:

```text
Claim | Evidence
```

The NLI component determines whether the supplied evidence supports, contradicts, or does not establish the claim.

> [!NOTE]
> Dataset Mode does not automatically search the internet. A writing-style classification is not independent proof that a news claim is true or false.

### 🟢 Mode B — Live Search Verification

Live Search Mode is designed to verify claims against relevant information available online.

It combines web search, semantic relevance analysis, transformer-based inference, and source credibility assessment.

#### Working Process

1. The user enters a claim, headline, or supported URL.
2. The verification engine processes the input.
3. SearXNG retrieves relevant search results.
4. Available evidence is collected.
5. Relevant information is selected.
6. Natural Language Inference compares the evidence with the claim.
7. Source credibility is considered.
8. The system generates a verification result.
9. Supporting information and source links are displayed.

### Comparison of Both Modes

| Parameter | Dataset Mode | Live Search Mode |
|---|---|---|
| Approach | Trained models | Evidence-based verification |
| Internet | Not required after local setup | Required |
| Primary technology | TF-IDF, SVM, offline NLI | Search and transformer NLI |
| Data source | Trained datasets or supplied evidence | Retrieved online evidence |
| Current events | Limited | Supported when evidence is available |
| External sources | No automatic retrieval | Yes |
| Processing speed | Generally faster | Depends on search and inference |
| Main purpose | Text classification | Factual claim verification |

---

## 7. Technology Stack

### Programming Languages

| Technology | Purpose |
|---|---|
| Python | Core application and AI development |
| HTML5 | Web interface structure |
| CSS3 | Interface design and styling |
| JavaScript | Frontend interaction and API communication |
| YAML | Service configuration |

### Machine Learning and Deep Learning

| Technology | Purpose |
|---|---|
| Scikit-learn | Classical machine learning |
| NumPy | Numerical operations |
| SciPy | Scientific and mathematical computation |
| Pandas | Dataset processing |
| PyTorch | Deep learning inference |
| Transformers | Pretrained transformer models |
| Sentence Transformers | Semantic text representations |
| Hugging Face Hub | Pretrained model distribution |
| Accelerate | Model execution support |
| Safetensors | Model weight serialization |
| SentencePiece | Text tokenization support |

### Backend and Infrastructure

| Technology | Purpose |
|---|---|
| Flask | Python web framework |
| Werkzeug | Web application utilities |
| Requests | HTTP communication |
| Python-dotenv | Environment configuration |
| SearXNG | Open-source metasearch engine |
| Docker | Containerized search service |
| Docker Compose | Service management |
| JSON | Structured API communication |

### Development Environment

| Tool | Purpose |
|---|---|
| Google Colab | Dataset experiments and model training |
| Jupyter Notebook | Interactive model development |
| Visual Studio Code | Application development |
| Git | Version control |
| GitHub | Source code hosting |

---

## 8. Datasets

The project includes training notebooks associated with ISOT, LIAR, and XNLI.

### 8.1 ISOT Fake News Dataset

The ISOT dataset contains labeled real and fake news articles.

It is used to learn textual and linguistic patterns associated with different categories of news.

**Purpose:**

- News text classification.
- Feature extraction.
- Supervised machine learning.
- Fake and real news pattern analysis.

[ISOT Dataset Information](https://www.uvic.ca/engineering/ece/isot/datasets/)

### 8.2 LIAR Dataset

The LIAR dataset contains short political statements annotated with truthfulness labels.

Its original labels include:

- True
- Mostly True
- Half True
- Barely True
- False
- Pants on Fire

It provides training material for statement-level classification.

[LIAR Research Paper](https://aclanthology.org/P17-2067/)

### 8.3 XNLI Dataset

XNLI stands for Cross-lingual Natural Language Inference.

It contains sentence pairs annotated according to their semantic relationships.

| Label | Meaning |
|---|---|
| Entailment | Evidence supports the statement |
| Contradiction | Evidence conflicts with the statement |
| Neutral | Evidence does not establish the statement |

XNLI is associated with the offline claim-evidence inference component.

[XNLI Dataset](https://huggingface.co/datasets/facebook/xnli)

### Dataset Summary

| Dataset | Primary Task | Learning Approach |
|---|---|---|
| ISOT | News classification | Supervised learning |
| LIAR | Statement classification | Supervised learning |
| XNLI | Natural language inference | Supervised semantic learning |

---

## 9. Algorithms and Techniques

### 9.1 TF-IDF

TF-IDF stands for Term Frequency–Inverse Document Frequency.

It converts text into numerical representations based on the importance of words within a document and across a collection of documents.

The general formula is:

```math
TFIDF(t,d)=TF(t,d)\times IDF(t)
```

Where:

- TF represents term frequency.
- IDF represents inverse document frequency.
- t represents a term.
- d represents a document.

TF-IDF helps machine learning models identify informative textual patterns.

### 9.2 Support Vector Machine

Support Vector Machine (SVM) is a supervised machine learning algorithm used for classification.

It attempts to identify a decision boundary that separates different classes.

In this project, trained SVM models analyze TF-IDF features associated with ISOT and LIAR.

```mermaid
flowchart LR
    A["Input Text"] --> B["TF-IDF Vector"]
    B --> C["SVM Classifier"]
    C --> D["Decision Margin"]
    D --> E["Classification"]

    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef green fill:#DCFCE7,stroke:#16A34A,color:#14532D
    class A,B,C,D blue
    class E green
```

### 9.3 Semantic Embeddings

Semantic embeddings represent textual information as numerical vectors that capture contextual meaning.

Unlike traditional keyword matching, embeddings can identify relationships between sentences that use different words but express similar ideas.

They support relevant evidence selection.

### 9.4 Cosine Similarity

Cosine similarity measures the similarity between two vectors.

```math
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
```

It is commonly used to compare semantic representations of claims and evidence.

### 9.5 Transformer Architecture

Transformers are deep learning architectures designed to understand relationships between tokens using attention mechanisms.

They provide contextual representations of text and are widely used in Natural Language Processing.

The verification system uses transformer-based inference rather than relying only on keyword matching.

### 9.6 mDeBERTa-v3

mDeBERTa-v3 is a multilingual transformer model architecture.

The project uses pretrained transformer-based Natural Language Inference for claim-evidence comparison.

Associated pretrained model:

[MoritzLaurer/mDeBERTa-v3-base-mnli-xnli](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli)

The model helps identify whether evidence supports or contradicts a submitted claim.

### 9.7 Natural Language Inference

Natural Language Inference determines the logical relationship between two pieces of text.

- **Premise:** Retrieved or supplied evidence.
- **Hypothesis:** The claim submitted by the user.

```mermaid
flowchart TD
    A["Claim / Hypothesis"] --> C["Tokenization"]
    B["Evidence / Premise"] --> C
    C --> D["Transformer Model"]
    D --> E["Classification Layer"]
    E --> F["Entailment"]
    E --> G["Contradiction"]
    E --> H["Neutral"]

    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef purple fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef green fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef red fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D
    classDef yellow fill:#FEF3C7,stroke:#D97706,color:#78350F

    class A,B,C blue
    class D,E purple
    class F green
    class G red
    class H yellow
```

| Relationship | Interpretation |
|---|---|
| Entailment | Evidence supports the claim |
| Contradiction | Evidence conflicts with the claim |
| Neutral | Evidence is insufficient to establish the claim |

### 9.8 Hybrid Verification

The hybrid approach combines classical machine learning with deep learning and information retrieval.

Classical ML provides efficient text classification, while transformer-based inference and live evidence retrieval provide contextual verification.

---

## 10. Model Training Pipeline

The repository contains Jupyter notebooks for dataset-based model development.

The following diagram represents the conceptual training workflow.

```mermaid
flowchart TD
    A["Dataset Collection"] --> B["Data Preparation"]
    B --> C["Text Preprocessing"]
    C --> D["Label Preparation"]
    D --> E["Training and Testing Split"]
    E --> F["Feature Extraction"]
    F --> G["Model Training"]
    G --> H["Model Evaluation"]
    H --> I["Export Model Artifacts"]
    I --> J["Local Application Integration"]

    classDef data fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef train fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef deploy fill:#DCFCE7,stroke:#16A34A,color:#14532D

    class A,B,C,D,E data
    class F,G,H train
    class I,J deploy
```

### Training Notebooks

| Notebook | Responsibility |
|---|---|
| `Isot_and_liar.ipynb` | Dataset-based classification experiments |
| `Xnli_head.ipynb` | Natural Language Inference experiments |

### Model Integration

The trained model artifacts must be exported from the notebooks and placed in the appropriate local model directories.

The runtime application loads the available model artifacts for offline classification and inference.

Pretrained transformer models are used for semantic and inference tasks.

> [!IMPORTANT]
> The trained model files are not currently included in the public repository. Dataset Mode requires the appropriate locally exported model artifacts.

---

## 11. Live Verification Pipeline

The live verification engine retrieves online information and evaluates its relationship with the submitted claim.

```mermaid
flowchart TD
    A["User Claim"] --> B["Input Processing"]
    B --> C["Search Query"]
    C --> D["SearXNG"]
    D --> E["Search Results"]
    E --> F["Evidence Collection"]
    F --> G["Relevance Analysis"]
    G --> H["Relevant Evidence"]
    H --> I["Natural Language Inference"]
    I --> J["Credibility Assessment"]
    J --> K["Evidence Aggregation"]
    K --> L{"Decision"}
    L --> M["REAL"]
    L --> N["FAKE"]
    L --> O["UNVERIFIED"]

    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef cyan fill:#CFFAFE,stroke:#0891B2,color:#164E63
    classDef purple fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef green fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef red fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D
    classDef yellow fill:#FEF3C7,stroke:#D97706,color:#78350F

    class A,B,C blue
    class D,E,F,G,H cyan
    class I,J,K,L purple
    class M green
    class N red
    class O yellow
```

### Role of SearXNG

SearXNG is an open-source metasearch engine.

It acts as the information retrieval component of the verification system.

Its responsibilities include:

- Retrieving relevant online search results.
- Providing article links and available search snippets.
- Supporting JSON-based search communication.
- Connecting the application to external information sources.

SearXNG runs locally through Docker.

The configured local endpoint is:

```text
http://127.0.0.1:8888
```

The core search architecture does not require a commercial search API key.

### Evidence Analysis

Retrieved evidence is evaluated according to its relevance to the original claim.

The system then applies Natural Language Inference to determine whether the available evidence supports or contradicts the claim.

Search results alone are not treated as proof of factual accuracy.

---

## 12. Source Credibility Analysis

The project includes a dedicated credibility module for evaluating source information.

The credibility layer helps the verification engine consider the reliability of retrieved evidence.

Relevant information includes:

- Publisher identity.
- Source trust tier.
- Source trust weight.
- Evidence relevance.
- Supporting or contradictory stance.

```mermaid
flowchart LR
    A["Retrieved Evidence"] --> B["Publisher Information"]
    B --> C["Credibility Assessment"]
    C --> D["Trust Weight"]
    D --> E["Evidence Aggregation"]

    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef purple fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    class A,B blue
    class C,D,E purple
```

Credibility scores are indicators used during verification. They do not guarantee that an individual article is factually correct.

---

## 13. Decision Making

The system presents three primary result categories.

| Classification | Interpretation |
|---|---|
| 🟢 **REAL** | Available analysis supports the claim or predicts a real-news pattern |
| 🔴 **FAKE** | Available analysis contradicts the claim or predicts a suspicious pattern |
| 🟡 **UNVERIFIED** | Available information is insufficient to establish a reliable result |

### Result Information

Depending on the selected mode, the application may provide:

- Verification verdict.
- Explanation.
- Confidence score.
- Extracted claim.
- Counter-truth.
- Source links.
- Publisher information.
- Evidence stance.
- Credibility information.
- Processing time.

### Counter-Truth

When a claim is classified as false and corrective evidence is available, the system can present information describing what the retrieved evidence indicates instead.

### Confidence Score

The confidence score represents the confidence associated with a model prediction or verification decision.

It should not be interpreted as a guaranteed probability that the claim is factually correct.

---

## 14. Frontend and Backend

### Frontend

The frontend is implemented using HTML, CSS, and JavaScript.

It provides an interactive interface through which users can submit claims and view verification results.

Frontend responsibilities include:

- Accepting user input.
- Selecting verification mode.
- Sending verification requests.
- Displaying classification results.
- Presenting explanations and evidence.
- Displaying verification history.

### Backend

The backend is developed using Flask.

It manages communication between the frontend and the verification engine.

Backend responsibilities include:

- Request validation.
- Mode selection.
- Model execution.
- Evidence retrieval coordination.
- Result generation.
- JSON response handling.
- Verification history management.

### Frontend–Backend Communication

```mermaid
sequenceDiagram
    actor User
    participant UI as Web Interface
    participant API as Flask Backend
    participant Engine as Verification Engine
    participant Search as SearXNG

    User->>UI: Enter claim and select mode
    UI->>API: POST /api/verify
    API->>Engine: Process verification request

    alt Dataset Mode
        Engine->>Engine: Execute offline models
    else Live Search Mode
        Engine->>Search: Search for evidence
        Search-->>Engine: Search results
        Engine->>Engine: Analyze evidence
    end

    Engine-->>API: Verification result
    API-->>UI: JSON response
    UI-->>User: Display verdict and explanation
```

---

## 15. Project Structure

```text
Fake-News-Detector/
│
├── notebooks/
│   ├── Isot_and_liar.ipynb
│   └── Xnli_head.ipynb
│
├── config/                     # Local configuration
│   └── searxng.yml              # Private local file
│
├── models/                     # Local trained artifacts
│   ├── isot/
│   └── liar/
│
├── app.py
├── claim_check.py
├── credibility.py
├── docker-compose.yml
├── fast_mode.py
├── index.html
├── live_check.py
├── requirements.txt
├── run_cli.py
├── style_check.py
├── whatsapp_bot.py
├── .gitignore
└── README.md
```

### Module Description

| File | Responsibility |
|---|---|
| `app.py` | Flask application and API endpoints |
| `index.html` | Browser-based user interface |
| `run_cli.py` | Verification engine adapter and CLI components |
| `claim_check.py` | Claim-evidence analysis components |
| `style_check.py` | Dataset-based writing-style classification |
| `live_check.py` | Live evidence retrieval and verification |
| `fast_mode.py` | Optimized verification components |
| `credibility.py` | Source credibility and audit functionality |
| `docker-compose.yml` | SearXNG container configuration |
| `requirements.txt` | Python package dependencies |
| `whatsapp_bot.py` | WhatsApp-related module; integration status may vary |
| `notebooks/` | Model development and training notebooks |
| `config/` | Private local service configuration |
| `models/` | Locally stored trained model artifacts |
| `.gitignore` | Excludes private and unnecessary local files |

> [!NOTE]
> The `config/searxng.yml` and `models/` paths are required locally for their respective features but are excluded from the public repository.

---

## 16. Installation and Setup

### System Requirements

- Python environment compatible with the dependencies.
- Git.
- Docker Desktop for local SearXNG.
- Internet connection for live verification and initial model downloads.
- Sufficient RAM and storage for transformer models.

A Python 3.10 or 3.11 environment is a reasonable starting point.

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Princekr68/Fake-News-Detector.git
cd Fake-News-Detector
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 — Configure Local Models

Open the training notebooks from the `notebooks/` directory.

Run the relevant training and export procedures.

Place the exported model artifacts in the directories expected by the application.

```text
models/
├── isot/
└── liar/
```

Additional offline NLI artifacts should be placed according to the notebook export and runtime configuration.

### Step 5 — Configure SearXNG

Create a directory named `config`.

Inside the directory, create:

```text
searxng.yml
```

Generate a private secret key:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Add the following configuration:

```yaml
use_default_settings: true

server:
  secret_key: "REPLACE_WITH_YOUR_PRIVATE_RANDOM_KEY"
  limiter: false
  public_instance: false

search:
  formats:
    - html
    - json
```

Replace the placeholder with the generated private key.

Never commit the actual secret key to a public repository.

### Step 6 — Start Docker Desktop

Open Docker Desktop and wait for the Docker Engine to start.

Then execute:

```bash
docker compose up -d
```

Check the container status:

```bash
docker compose ps
```

The local search service should be accessible at:

```text
http://127.0.0.1:8888
```

### Step 7 — Start the Application

```bash
python app.py
```

### Step 8 — Open the Web Interface

Open the following address in a web browser:

```text
http://127.0.0.1:5000
```

The Flask application serves the frontend directly.

A separate Live Server extension is not required.

### Application Startup Architecture

```mermaid
flowchart TD
    A["Start Docker Desktop"] --> B["Docker Compose"]
    B --> C["SearXNG :8888"]
    D["python app.py"] --> E["Flask :5000"]
    C --> E
    F["Web Browser"] --> E
    E --> G["Verification Engine"]
    G --> H["AI Models"]
    G --> C

    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef purple fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef green fill:#DCFCE7,stroke:#16A34A,color:#14532D

    class A,B,C blue
    class D,E,G,H purple
    class F green
```

### Stop the Application

Press `Ctrl + C` in the Flask terminal.

To stop the Docker service:

```bash
docker compose down
```

---

## 17. API Documentation

### Base URL

```text
http://127.0.0.1:5000
```

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the web interface |
| POST | `/api/verify` | Verifies a submitted claim |
| GET | `/api/history` | Returns recent verification history |
| DELETE | `/api/history` | Clears verification history |

### Live Verification Request

**Endpoint:** `POST /api/verify`

```json
{
  "query": "Chandrayaan-3 landed on the Moon.",
  "mode": "live"
}
```

### Dataset Verification Request

```json
{
  "query": "Enter a news headline here.",
  "mode": "dataset"
}
```

### Offline Claim-Evidence Request

```json
{
  "query": "The Earth orbits the Sun | Earth revolves around the Sun.",
  "mode": "dataset"
}
```

### Live Response Fields

| Field | Description |
|---|---|
| `query` | Submitted input |
| `mode` | Selected verification mode |
| `input_type` | Detected input category |
| `extracted_claim` | Extracted claim when available |
| `verdict` | Primary classification |
| `verdict_full` | Detailed classification |
| `headline` | Result headline or corrective information |
| `reason` | Verification explanation |
| `confidence` | Verification confidence |
| `avg_credibility` | Average credibility information |
| `articles_read` | Number of articles processed |
| `latency_s` | Processing time in seconds |
| `cached` | Indicates cached result usage |
| `web_error` | Search or web-related error information |
| `sources` | Retrieved evidence source details |

Dataset Mode returns a different response structure depending on whether style classification or offline NLI is selected.

---

## 18. Testing Examples

The following claims can be used to evaluate the application.

These are suggested test cases, not recorded benchmark results.

| Test Claim | Expected Factual Classification |
|---|---|
| Chandrayaan-3 landed on the Moon. | REAL |
| Chandrayaan-3 never landed on the Moon. | FAKE |
| India won the 2024 Men's T20 World Cup. | REAL |
| South Africa won the 2024 Men's T20 World Cup. | FAKE |
| C. V. Raman won the 1930 Nobel Prize in Physics. | REAL |
| Albert Einstein won the 1930 Nobel Prize in Physics. | FAKE |
| A major event will happen tomorrow without any identifiable evidence. | UNVERIFIED |

Actual results depend on model behavior, evidence availability, and search quality.

### Recommended Testing Categories

- Historical factual claims.
- Recently published news.
- Contradictory statements.
- Ambiguous claims.
- Claims with insufficient evidence.
- Public article URLs.
- Offline claim-evidence pairs.

---

## 19. Model Evaluation

The following metrics are appropriate for evaluating classification models.

### Accuracy

Measures the proportion of correctly classified predictions.

```math
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
```

### Precision

Measures the proportion of predicted positive results that are correct.

```math
Precision=\frac{TP}{TP+FP}
```

### Recall

Measures the proportion of actual positive cases identified correctly.

```math
Recall=\frac{TP}{TP+FN}
```

### F1 Score

Represents the harmonic mean of precision and recall.

```math
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
```

### Confusion Matrix

| Actual / Predicted | Fake | Real |
|---|---|---|
| Fake | True Positive | False Negative |
| Real | False Positive | True Negative |

In this example, Fake is treated as the positive class.

### Live Verification Evaluation

Live verification should additionally be evaluated using:

- Evidence retrieval quality.
- Claim-evidence relevance.
- Source credibility.
- Verdict correctness.
- Appropriate use of uncertain classifications.
- Processing latency.

No numerical accuracy or benchmark claims are provided without verified experimental results.

---

## 20. Performance Optimization

The application incorporates optimization mechanisms to improve local execution.

| Technique | Purpose |
|---|---|
| Shared Verification Engine | Avoids repeatedly initializing the engine |
| Fast Mode | Supports an optimized verification workflow |
| Query Caching | Reduces repeated verification work |
| Thread Synchronization | Coordinates access to the shared engine |
| Selective Evidence Analysis | Limits unnecessary processing |
| Local Model Reuse | Reduces repeated model initialization |
| Limited Source Display | Presents a concise set of evidence sources |

The Flask application initializes a shared verification engine with fast mode enabled.

Performance depends on available RAM, CPU, model size, network speed, and search response time.

---

## 21. Security and Privacy

The project uses local configuration and excludes sensitive or unnecessary files from version control.

### Security Practices

- Keep secret keys outside public repositories.
- Store private configuration locally.
- Exclude environment files from Git.
- Avoid committing authentication tokens.
- Restrict the local search service to localhost.
- Avoid uploading private verification logs.
- Review dependencies before public deployment.

### Ignored Files

```gitignore
__pycache__/
*.pyc
.env
.venv/
venv/
logs/
.ipynb_checkpoints/
models/
config/searxng.yml
```

### Local Service Ports

| Service | Address |
|---|---|
| Flask Application | 127.0.0.1:5000 |
| SearXNG | 127.0.0.1:8888 |

The current application is intended for local development and academic demonstration.

Public deployment would require additional authentication, access control, input validation, rate limiting, and security review.

> [!WARNING]
> Live Search Mode communicates with external information sources. Users should avoid submitting confidential or personally sensitive information.

---

## 22. Applications

The system can support several educational and research applications.

| Application | Purpose |
|---|---|
| Digital Journalism | Preliminary claim analysis |
| Social Media | Evaluating potentially misleading posts |
| Education | Teaching misinformation awareness |
| Academic Research | Studying NLP and verification systems |
| News Analysis | Comparing claims with available evidence |
| Media Literacy | Encouraging source-based information evaluation |
| AI Research | Exploring hybrid ML and DL architectures |

The system is intended to assist human judgment rather than replace professional fact-checking.

---

## 23. Limitations

- Dataset models may learn writing patterns rather than factual truth.
- Historical datasets may not represent newly emerging misinformation.
- Live verification depends on internet connectivity.
- Search engines may return incomplete or irrelevant information.
- Some websites restrict automated content access.
- Social media posts behind login walls may not be accessible.
- Transformer models may misunderstand complex claims.
- Conflicting evidence can produce uncertain results.
- Model confidence does not guarantee factual accuracy.
- Initial model downloads may require considerable storage.
- Large models may require significant system memory.
- Trained model artifacts require separate local setup.
- The current repository is not a complete production deployment.

---

## 24. Future Enhancements

Potential future improvements include:

- Expanded multilingual news verification.
- Image and video misinformation detection.
- Deepfake detection.
- OCR-based screenshot analysis.
- Browser extension integration.
- Mobile application development.
- Improved evidence ranking.
- Automated claim decomposition.
- More comprehensive source credibility analysis.
- Knowledge graph integration.
- Improved confidence calibration.
- Authenticated public deployment.
- Automated model evaluation.
- Expanded fact-checking datasets.
- Fully configured messaging platform integration.

These enhancements represent future development possibilities and are not claimed as currently implemented features.

---

## 25. Developer

<div align="center">

### Prince Kumar

**Artificial Intelligence · Machine Learning · Deep Learning · NLP**

[![GitHub](https://img.shields.io/badge/GitHub-Princekr68-181717?style=for-the-badge&logo=github)](https://github.com/Princekr68)

</div>

---

## References and Resources

- [Python](https://www.python.org/)
- [Scikit-learn](https://scikit-learn.org/)
- [PyTorch](https://pytorch.org/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Sentence Transformers](https://www.sbert.net/)
- [Flask](https://flask.palletsprojects.com/)
- [SearXNG](https://docs.searxng.org/)
- [Docker](https://docs.docker.com/)
- [LIAR Dataset Research Paper](https://aclanthology.org/P17-2067/)
- [XNLI Dataset](https://huggingface.co/datasets/facebook/xnli)

---

## Project Disclaimer

This project is developed for educational, academic, and research purposes.

The results generated by artificial intelligence models should not be considered definitive proof of factual accuracy.

Users are encouraged to independently verify important information using authoritative and reliable sources.

---

<div align="center">

### 🛡️ FAKE NEWS DETECTOR

**Detect Misinformation. Analyze Evidence. Encourage Informed Decisions.**

![AI](https://img.shields.io/badge/Artificial_Intelligence-2563EB?style=for-the-badge)
![Research](https://img.shields.io/badge/Research_Project-7C3AED?style=for-the-badge)
![Fact Checking](https://img.shields.io/badge/Evidence_Based_Verification-16A34A?style=for-the-badge)

**If you find this project useful, consider giving the repository a ⭐.**

</div>
