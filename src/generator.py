import os
from dotenv import load_dotenv
import ollama

load_dotenv()


def build_rag_prompt(
    query: str,
    context_chunks: list[dict],
    is_comparison: bool = False,
) -> str:
    """
    Constructs a grounded academic prompt enforcing strict page-level citations.
    """
    context_sections = []
    papers_present = set()

    for i, chunk in enumerate(context_chunks, start=1):
        paper = chunk.get("paper_name", "Unknown Paper")
        page = chunk.get("page", "Unknown Page")
        text = chunk.get("compressed_text", chunk.get("text", "")).strip()
        papers_present.add(paper)

        section = f"--- [EXCERPT #{i} | Paper: {paper} | Page: {page}] ---\n{text}"
        context_sections.append(section)

    formatted_context = "\n\n".join(context_sections)

    comparison_instruction = ""
    if (
        is_comparison
        or len(papers_present) > 1
        or "compare" in query.lower()
        or "versus" in query.lower()
    ):
        comparison_instruction = (
            "\n5. Comparison Format:\n"
            "   - Provide an Executive Comparison Summary.\n"
            "   - Create a Markdown Comparison Table covering Architecture, Parameters, "
            "Dataset, Latency, and Accuracy where available.\n"
            "   - Include inline citations [Paper Name, Page X] in each relevant cell.\n"
            "   - Explain key differences and trade-offs."
        )

    prompt = f"""You are an expert AI Research Assistant specialized in scientific literature analysis.

Answer the user's question using ONLY the research paper excerpts provided below.

STRICT INSTRUCTIONS:
1. Grounding: Use only facts and metrics from the excerpts. Never invent or extrapolate information.
2. Citations: Whenever you state a fact, finding, or number, append an exact inline citation in this format: [Paper Name, Page X].
3. Formatting: Be concise, structured, and factual. Use bullet points or tables where helpful.
4. Missing Information: If the excerpts do not contain enough information, state:
   "The provided paper excerpts do not contain sufficient information to answer this question."{comparison_instruction}

EXCERPTS FROM UPLOADED PAPERS:
============================================================
{formatted_context}
============================================================

USER QUESTION: {query}

ANSWER (with page-level citations):"""
    return prompt


def _extract_citations(context_chunks: list[dict]) -> list[dict]:
    """Deduplicates (paper_name, page) references while preserving retrieval order."""
    citations = []
    seen = set()
    for c in context_chunks:
        ref = (c.get("paper_name"), c.get("page"))
        if ref not in seen:
            seen.add(ref)
            citations.append({
                "paper_name": c.get("paper_name"),
                "page": c.get("page"),
                "chunk_id": c.get("chunk_id"),
            })
    return citations


class LLMGenerator:
    """
    Generates grounded answers with page-level citations using a local Ollama server.
    Automatically resolves configured model names against locally pulled Ollama models.
    """

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key
        self.host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.model_name = model or os.getenv("OLLAMA_MODEL") or "qwen2.5:7b"
        self.client = ollama.Client(host=self.host)

    def get_available_models(self) -> list[str]:
        """Returns a list of model names currently installed on the local Ollama server."""
        try:
            response = self.client.list()
            models = getattr(response, "models", None)
            if models is None and isinstance(response, dict):
                models = response.get("models", [])
            names = []
            for m in models or []:
                name = getattr(m, "model", None) or (m.get("model") if isinstance(m, dict) else None)
                if name:
                    names.append(name)
            return names
        except Exception:
            return []

    def resolve_model(self, model_name: str | None = None) -> str:
        """
        Resolves the target model against locally installed Ollama models so unpulled tags
        gracefully fall back to a matching local model instead of failing with HTTP 404.
        """
        requested = (
            model_name
            if model_name and not model_name.startswith("gemini")
            else self.model_name
        )
        available = self.get_available_models()
        if not available:
            return requested

        if requested in available:
            return requested
        if f"{requested}:latest" in available:
            return f"{requested}:latest"

        # Match same family (e.g., qwen2.5:7b -> qwen2.5-coder:7b or qwen2.5-coder:1.5b)
        base = requested.split(":")[0].lower()
        family_matches = [m for m in available if m.lower().startswith(base)]
        if family_matches:
            # Prefer 7b if requested 7b, otherwise first family match
            size_hint = requested.split(":")[1].lower() if ":" in requested else ""
            for m in family_matches:
                if size_hint and size_hint in m.lower():
                    return m
            return family_matches[0]

        return available[0]

    def generate_answer(
        self,
        query: str,
        context_chunks: list[dict],
        temperature: float = 0.2,
        model_name: str | None = None,
        is_comparison: bool = False,
    ) -> dict:
        """Generates a complete answer from compressed context chunks via Ollama."""
        if not context_chunks:
            return {
                "answer": "No relevant excerpts were found in the uploaded research papers.",
                "citations": [],
                "model_used": "none",
                "prompt": "",
            }

        prompt = build_rag_prompt(query, context_chunks, is_comparison=is_comparison)
        citations = _extract_citations(context_chunks)
        chosen_model = self.resolve_model(model_name)

        try:
            response = self.client.chat(
                model=chosen_model,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": temperature,
                    "num_predict": 1024,
                    "num_ctx": 4096,
                },
            )
            msg = getattr(response, "message", None)
            answer_text = (
                msg.content if msg is not None else response["message"]["content"]
            )
            return {
                "answer": answer_text,
                "citations": citations,
                "model_used": chosen_model,
                "prompt": prompt,
            }
        except Exception as e:
            return {
                "answer": (
                    f"Ollama generation failed ({chosen_model} at {self.host}): {e}. "
                    "Ensure Ollama is running (`ollama serve`) and the model is pulled."
                ),
                "citations": citations,
                "model_used": chosen_model,
                "prompt": prompt,
            }

    def generate_answer_stream(
        self,
        query: str,
        context_chunks: list[dict],
        temperature: float = 0.2,
        model_name: str | None = None,
        is_comparison: bool = False,
    ):
        """Yields answer tokens in real time from the local Ollama server."""
        if not context_chunks:
            yield "No relevant excerpts were found in the uploaded research papers."
            return

        prompt = build_rag_prompt(query, context_chunks, is_comparison=is_comparison)
        chosen_model = self.resolve_model(model_name)

        try:
            stream = self.client.chat(
                model=chosen_model,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
                options={
                    "temperature": temperature,
                    "num_predict": 1024,
                    "num_ctx": 4096,
                },
            )
            for chunk in stream:
                msg = getattr(chunk, "message", None)
                text = msg.content if msg is not None else chunk["message"]["content"]
                if text:
                    yield text
        except Exception as e:
            yield (
                f"\n\nOllama streaming failed ({chosen_model} at {self.host}): {e}. "
                "Ensure Ollama is running (`ollama serve`) and the model is pulled."
            )
