# Semantic Book Recommender System

This project is an AI-powered book recommendation engine that allows users to find books based on natural language queries (semantic search) and filter results by emotional tone and category. It utilizes Large Language Models (LLMs) for text classification, sentiment analysis, and vector embeddings.

## Project Structure & File Explanations

### 1. Data Processing Pipeline (Notebooks)

The project follows a sequential data processing pipeline, where each notebook performs a specific transformation on the dataset.

#### `data-exploration.ipynb`
*   **Purpose**: Initial data cleaning and exploration.
*   **What it does**:
    *   Loads the raw dataset.
    *   Cleans missing values and standardizes formats.
    *   **Output**: Generates `books_cleaned.csv`.

#### `text-classification.ipynb`
*   **Purpose**: To fill in missing book categories using AI.
*   **How it works**:
    *   Uses a **Zero-Shot Classification** model (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) to predict categories for books that have missing metadata.
    *   Classifies books into genres like "Fiction", "Non-Fiction", "Fantasy", "Mystery", etc., based on their descriptions.
    *   **Output**: Generates `books_with_categories.csv`.

#### `sentiment-analysis.ipynb`
*   **Purpose**: To analyze the emotional tone of each book.
*   **How it works**:
    *   Uses a **Text Classification** model (`j-hartmann/emotion-english-distilroberta-base`) to detect emotions in book descriptions.
    *   Classifies text into emotions such as "Joy", "Sadness", "Suspense", "Fear", "Surprise", "Anger", etc.
    *   **Output**: Generates `books_with_emotions.csv` (The final dataset used by the dashboard).

#### `vector-search.ipynb`
*   **Purpose**: To build the semantic search engine.
*   **How it works**:
    *   Prepares the text data (`tagged_descriptions.txt`) for embedding.
    *   Uses **HuggingFace Embeddings** (`all-MiniLM-L6-v2`) to convert book descriptions into numerical vectors.
    *   Stores these vectors in a **ChromaDB** (Vector Database) for fast similarity search.
    *   **Output**: Creates the `chroma_db_hf/` directory (Persistent Vector Store).

### 2. Application

#### `gradio_dashboard.py`
*   **Purpose**: The main user interface for the recommender system.
*   **How it works**:
    *   Loads the final dataset (`books_with_emotions.csv`).
    *   Connects to the pre-built Vector Database (`chroma_db_hf`).
    *   Provides a **Gradio** web interface where users can:
        *   Enter a natural language query (e.g., "A story about a robot learning to love").
        *   Select a Category (Genre).
        *   Select an Emotional Tone (e.g., "Happy", "Suspenseful").
    *   Retrieves the most relevant books using vector similarity and filters them by the selected criteria.

### 3. Data Files & Artifacts

*   **`books_cleaned.csv`**: The result of the initial cleaning process.
*   **`books_with_categories.csv`**: Dataset enriched with AI-predicted categories.
*   **`books_with_emotions.csv`**: The final, fully enriched dataset containing both categories and emotion scores.
*   **`tagged_descriptions.txt`**: A text file containing formatted book descriptions used to generate vector embeddings.
*   **`chroma_db_hf/`**: The folder containing the persistent Chroma Vector Database. This allows the app to run without re-calculating embeddings every time.
*   **`requirement.txt`**: Lists all Python dependencies required to run the project.

## How to Run

1.  **Install Dependencies**:
    ```bash
    pip install -r requirement.txt
    ```

2.  **Run the Dashboard**:
    ```bash
    python gradio_dashboard.py
    ```
    This will launch a local web server (usually at `http://127.0.0.1:7860`) where you can interact with the recommender.

## Technologies Used
*   **Python**: Core programming language.
*   **Pandas**: Data manipulation.
*   **LangChain**: Framework for working with LLMs and Vector Stores.
*   **ChromaDB**: Vector Database for semantic search.
*   **Hugging Face Transformers**: For Zero-Shot Classification and Sentiment Analysis models.
*   **Gradio**: For building the web interface.
