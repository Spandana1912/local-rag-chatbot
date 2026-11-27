
import json
import re
import time
from pathlib import Path

import ollama


# ============================================================
# 1. LLM JUDGE
# ============================================================

def _judge(model, prompt):
    """Ask a local LLM to score an answer between 0 and 1."""

    try:
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            options={"temperature": 0},
        )

        content = response["message"]["content"]

        if not content:
            return None, "Empty response from judge model."

        match = re.search(
            r"SCORE\s*:\s*(0(?:\.\d+)?|1(?:\.0+)?|\.\d+)",
            content,
            re.IGNORECASE,
        )

        if not match:
            return None, "Could not parse judge score: " + content[:200]

        score = float(match.group(1))
        score = max(0.0, min(1.0, score))

        reason_match = re.search(
            r"REASON\s*:\s*(.*)",
            content,
            re.IGNORECASE | re.DOTALL,
        )

        reason = (
            reason_match.group(1).strip()
            if reason_match
            else content
        )

        return score, reason

    except Exception as exc:
        return None, f"Judge error: {exc}"


# ============================================================
# 2. FAITHFULNESS EVALUATION
# ============================================================

def evaluate_faithfulness(model, question, context, answer):

    prompt = f"""
You are evaluating a Retrieval-Augmented Generation system.

Determine whether the generated answer is supported by the
retrieved context.

Do not reward information that is absent from the context.

Question:
{question}

Retrieved Context:
{context}

Generated Answer:
{answer}

Give a score between 0 and 1.

1 = Fully supported by retrieved context.
0 = Unsupported or contradictory.

Return exactly:

SCORE: <number>
REASON: <short explanation>
"""

    return _judge(model, prompt)


# ============================================================
# 3. ANSWER RELEVANCE EVALUATION
# ============================================================

def evaluate_relevance(model, question, answer):

    prompt = f"""
You are evaluating the relevance of an answer.

Determine whether the answer directly addresses the
user's question.

Question:
{question}

Generated Answer:
{answer}

Give a score between 0 and 1.

1 = Highly relevant.
0 = Completely irrelevant.

Return exactly:

SCORE: <number>
REASON: <short explanation>
"""

    return _judge(model, prompt)


# ============================================================
# 4. SAFE CHUNK HANDLING
# ============================================================

def _safe_metadata(chunk):
    """Return metadata safely, even when it is None."""

    if not isinstance(chunk, dict):
        return {}

    metadata = chunk.get("metadata")

    return metadata if isinstance(metadata, dict) else {}


def _safe_chunk_text(chunk):
    """Extract document text safely."""

    if not isinstance(chunk, dict):
        return ""

    document = chunk.get("document")

    return str(document) if document is not None else ""


# ============================================================
# 5. RETRIEVAL METRICS
# ============================================================

def calculate_retrieval_metrics(case, retrieved_chunks, k):

    """
    Calculate:
    - Precision@K
    - Recall@K
    - Reciprocal Rank
    - Retrieval Hit

    Supports:
    1. relevant_chunk_ids for chunk-level evaluation.
    2. expected_source for source-level evaluation.
    """

    retrieved_chunks = retrieved_chunks or []

    valid_chunks = [
        chunk for chunk in retrieved_chunks[:k]
        if isinstance(chunk, dict)
    ]

    retrieved_ids = [
        chunk.get("id", "unknown")
        for chunk in valid_chunks
    ]

    retrieved_sources = [
        _safe_metadata(chunk).get("source", "unknown")
        for chunk in valid_chunks
    ]

    relevant_chunk_ids = case.get("relevant_chunk_ids") or []
    expected_source = case.get("expected_source")

    precision = None
    recall = None
    reciprocal_rank = None
    hit = None

    # Chunk-level evaluation
    if relevant_chunk_ids:

        relevant_ids = set(relevant_chunk_ids)

        relevant_found = [
            doc_id for doc_id in retrieved_ids
            if doc_id in relevant_ids
        ]

        hit = len(relevant_found) > 0

        precision = (
            len(relevant_found) / k
            if k > 0 else 0.0
        )

        recall = (
            len(relevant_found) / len(relevant_ids)
            if relevant_ids else 0.0
        )

        reciprocal_rank = 0.0

        for rank, doc_id in enumerate(retrieved_ids, start=1):

            if doc_id in relevant_ids:
                reciprocal_rank = 1 / rank
                break

    # Source-level evaluation
    elif expected_source:

        relevant_found = [
            source for source in retrieved_sources
            if source == expected_source
        ]

        hit = len(relevant_found) > 0

        precision = (
            len(relevant_found) / k
            if k > 0 else 0.0
        )

        reciprocal_rank = 0.0

        for rank, source in enumerate(retrieved_sources, start=1):

            if source == expected_source:
                reciprocal_rank = 1 / rank
                break

        # Source-level Recall@K cannot be calculated
        # without knowing all relevant chunks.

    return {
        "retrieval_hit": hit,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "reciprocal_rank": reciprocal_rank,
        "retrieved_ids": retrieved_ids,
        "retrieved_sources": sorted(set(retrieved_sources)),
    }


# ============================================================
# 6. COMPLETE EVALUATION SUITE
# ============================================================

def run_eval_suite(
    dataset_path,
    retriever,
    answer_fn,
    judge_model="llama3.2",
    progress_cb=None,
    n_results=5,
    retrieval_kwargs=None,
):

    """
    Run the complete RAG evaluation benchmark.

    Retrieval metrics are calculated independently.
    LLM judge failures do not stop the benchmark.
    """

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_path}"
        )

    with open(dataset_path, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    if not isinstance(test_cases, list):
        raise ValueError(
            "Evaluation dataset must contain a JSON list."
        )

    if not test_cases:
        raise ValueError("Evaluation dataset is empty.")

    for index, case in enumerate(test_cases):

        if not isinstance(case, dict):
            raise ValueError(
                f"Evaluation case {index + 1} must be a JSON object."
            )

        if not case.get("question"):
            raise ValueError(
                f"Question missing in evaluation case {index + 1}."
            )

    results = []

    retrieval_kwargs = retrieval_kwargs or {}
    total = len(test_cases)

    for index, case in enumerate(test_cases):

        question = case["question"]

        total_start = time.perf_counter()

        # ----------------------------------------------------
        # A. RETRIEVAL
        # ----------------------------------------------------

        retrieval_start = time.perf_counter()

        try:

            chunks = retriever.search(
                question,
                n_results=n_results,
                **retrieval_kwargs,
            ) or []

        except Exception as exc:

            print(f"Retrieval error for question {index + 1}: {exc}")
            chunks = []

        retrieval_latency = (
            time.perf_counter() - retrieval_start
        ) * 1000

        retrieval_metrics = calculate_retrieval_metrics(
            case,
            chunks,
            n_results,
        )

        # ----------------------------------------------------
        # B. ANSWER GENERATION
        # ----------------------------------------------------

        generation_start = time.perf_counter()

        try:

            answer = answer_fn(question, chunks)

            if answer is None:
                answer = ""

            answer = str(answer)

        except Exception as exc:

            answer = ""
            print(f"Answer generation error: {exc}")

        generation_latency = (
            time.perf_counter() - generation_start
        ) * 1000

        # ----------------------------------------------------
        # C. BUILD RETRIEVED CONTEXT
        # ----------------------------------------------------

        context = "\n\n".join(
            _safe_chunk_text(chunk)
            for chunk in chunks
            if isinstance(chunk, dict)
        )

        # ----------------------------------------------------
        # D. FAITHFULNESS
        # ----------------------------------------------------

        faithfulness, faithfulness_reason = (
            evaluate_faithfulness(
                judge_model,
                question,
                context,
                answer,
            )
        )

        # ----------------------------------------------------
        # E. ANSWER RELEVANCE
        # ----------------------------------------------------

        relevance, relevance_reason = (
            evaluate_relevance(
                judge_model,
                question,
                answer,
            )
        )

        # ----------------------------------------------------
        # F. TOTAL LATENCY
        # ----------------------------------------------------

        total_latency = (
            time.perf_counter() - total_start
        ) * 1000

        result = {
            "question": question,

            "expected_source": case.get("expected_source"),

            "relevant_chunk_ids": (
                case.get("relevant_chunk_ids") or []
            ),

            "answer": answer,

            "faithfulness": faithfulness,
            "faithfulness_reason": faithfulness_reason,

            "relevance": relevance,
            "relevance_reason": relevance_reason,

            "retrieval_latency_ms": round(
                retrieval_latency, 2
            ),

            "generation_latency_ms": round(
                generation_latency, 2
            ),

            "total_latency_ms": round(
                total_latency, 2
            ),

            **retrieval_metrics,
        }

        results.append(result)

        print(
            f"Evaluated {index + 1}/{total}: {question}"
        )

        # ----------------------------------------------------
        # G. PROGRESS CALLBACK
        # ----------------------------------------------------

        if progress_cb:

            progress_cb(
                index + 1,
                total,
                f"Evaluated question {index + 1}/{total}",
            )

    return results


# ============================================================
# 7. SAFE AVERAGE CALCULATION
# ============================================================

def _average(results, key):

    values = [
        result.get(key)
        for result in results
        if isinstance(result, dict)
        and isinstance(result.get(key), (int, float))
        and not isinstance(result.get(key), bool)
    ]

    if not values:
        return None

    return sum(values) / len(values)


# ============================================================
# 8. AGGREGATE EVALUATION METRICS
# ============================================================

def summarize(results):

    """Calculate aggregate metrics across evaluation questions."""

    results = results or []

    valid_results = [
        result for result in results
        if isinstance(result, dict)
    ]

    hit_values = [
        result.get("retrieval_hit")
        for result in valid_results
        if isinstance(result.get("retrieval_hit"), bool)
    ]

    hit_rate = (
        sum(hit_values) / len(hit_values)
        if hit_values else None
    )

    return {

        "total_questions": len(valid_results),

        "retrieval_hit_rate": hit_rate,

        "avg_precision": _average(
            valid_results,
            "precision_at_k",
        ),

        "avg_recall": _average(
            valid_results,
            "recall_at_k",
        ),

        "mrr": _average(
            valid_results,
            "reciprocal_rank",
        ),

        "avg_faithfulness": _average(
            valid_results,
            "faithfulness",
        ),

        "avg_relevance": _average(
            valid_results,
            "relevance",
        ),

        "avg_retrieval_latency_ms": _average(
            valid_results,
            "retrieval_latency_ms",
        ),

        "avg_generation_latency_ms": _average(
            valid_results,
            "generation_latency_ms",
        ),

        "avg_total_latency_ms": _average(
            valid_results,
            "total_latency_ms",
        ),
    }
