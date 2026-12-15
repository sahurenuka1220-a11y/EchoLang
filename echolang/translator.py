"""Translation engine with OPUS-MT, NLLB fallback, Argos offline, caching, confidence, and context awareness."""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from echolang.cache import TranslationCache
from echolang.config import EchoLangConfig
from echolang.detector import DetectionResult, detect_language
from echolang.languages import (
    get_installed_argos_pairs,
    get_language,
    is_hf_model_cached,
    verify_target_script_presence,
)
from echolang.utils import (
    check_internet_connectivity,
    chunk_text,
    get_logger,
    normalized_text_similarity,
    sha256_text,
)

logger = get_logger("echolang.translator")


@dataclass
class ContextInsight:
    matched_idioms: list[dict[str, str]] = field(default_factory=list)
    ambiguous_terms: list[dict[str, Any]] = field(default_factory=list)
    context_note: str = ""
    applied_paraphrase: str | None = None


@dataclass
class ConfidenceReport:
    score: float | None
    label: str
    signals: dict[str, Any]
    explanation: str


@dataclass
class TranslationResult:
    success: bool
    source_text: str
    translated_text: str
    source_lang: str
    target_lang: str
    detected_lang: str | None = None
    detection_confidence: float | None = None
    model_id: str = ""
    model_version: str = ""
    backend: str = ""
    from_cache: bool = False
    confidence: ConfidenceReport | None = None
    alternatives: list[str] = field(default_factory=list)
    context_insight: ContextInsight | None = None
    chunks_processed: int = 0
    error: str = ""


class TranslationEngine:
    """Thread-safe multilingual translation engine with caching and honest diagnostics."""

    def __init__(self, config: EchoLangConfig, cache: TranslationCache | None = None) -> None:
        self.config = config
        self.cache = cache
        self._lock = threading.Lock()
        self._hf_models: dict[str, tuple[Any, Any, str]] = {}
        self._idioms_cache: dict[str, Any] | None = None

    def _load_context_data(self) -> dict[str, Any]:
        if self._idioms_cache is not None:
            return self._idioms_cache
        path = self.config.data_dir / "context_idioms.json"
        if path.exists():
            try:
                self._idioms_cache = json.loads(path.read_text(encoding="utf-8"))
                return self._idioms_cache
            except Exception:
                pass
        self._idioms_cache = {"idioms": [], "ambiguous_terms": []}
        return self._idioms_cache

    def analyze_context(
        self, text: str, context_hint: str = "", paraphrase_idioms: bool = False
    ) -> ContextInsight:
        """Identify idioms, ambiguous terms, and optional contextual disambiguation."""
        data = self._load_context_data()
        lowered = text.lower()
        matched_idioms: list[dict[str, str]] = []
        ambiguous_terms: list[dict[str, Any]] = []
        working_text = text

        for item in data.get("idioms", []):
            phrase = item.get("phrase", "").lower()
            if phrase and phrase in lowered:
                matched_idioms.append(item)
                if paraphrase_idioms and item.get("suggested_english_paraphrase"):
                    # Replace case-insensitively while preserving surrounding text when exact phrase appears
                    import re

                    working_text = re.sub(
                        re.escape(item["phrase"]),
                        item["suggested_english_paraphrase"],
                        working_text,
                        flags=re.IGNORECASE,
                    )

        import re

        words = set(re.findall(r"[a-z]+", lowered))
        for term_entry in data.get("ambiguous_terms", []):
            term = term_entry.get("term", "").lower()
            if term and term in words:
                ambiguous_terms.append(term_entry)

        notes: list[str] = []
        if context_hint.strip():
            notes.append(f"Context domain selected: {context_hint.strip()}.")
        if matched_idioms:
            notes.append(
                f"Detected {len(matched_idioms)} idiomatic expression(s) that may translate poorly if taken literally."
            )
        if ambiguous_terms:
            notes.append(
                f"Found {len(ambiguous_terms)} polysemous word(s) with multiple meanings."
            )

        return ContextInsight(
            matched_idioms=matched_idioms,
            ambiguous_terms=ambiguous_terms,
            context_note=" ".join(notes),
            applied_paraphrase=working_text if (paraphrase_idioms and working_text != text) else None,
        )

    def _get_hf_model_version(self, model_id: str) -> str:
        """Compute a local version fingerprint from cached config.json or fallback tag."""
        try:
            from huggingface_hub import try_to_load_from_cache

            cfg_path = try_to_load_from_cache(
                repo_id=model_id,
                filename="config.json",
                cache_dir=str(self.config.models_dir),
            )
            if cfg_path and isinstance(cfg_path, (str, Path)) and Path(cfg_path).exists():
                content = Path(cfg_path).read_text(encoding="utf-8", errors="ignore")
                return f"hf-{sha256_text(content)[:10]}"
        except Exception:
            pass
        return "hf-default"

    def _load_hf_seq2seq(self, model_id: str, offline_only: bool) -> tuple[Any, Any, str]:
        """Load and cache a Hugging Face Seq2Seq model and tokenizer safely."""
        with self._lock:
            if model_id in self._hf_models:
                return self._hf_models[model_id]

        if offline_only and not is_hf_model_cached(model_id, self.config.models_dir):
            raise RuntimeError(
                f"Offline mode is active and model '{model_id}' is not downloaded locally."
            )

        if not offline_only and not is_hf_model_cached(model_id, self.config.models_dir):
            if not check_internet_connectivity(timeout=2.5):
                raise RuntimeError(
                    f"Cannot download model '{model_id}': no internet connection detected "
                    "and model is not cached locally."
                )

        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "ML libraries (transformers / torch / sentencepiece) unavailable or blocked: "
                f"{exc}. Install dependencies with: pip install -r requirements.txt"
            ) from exc

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                cache_dir=str(self.config.models_dir),
                local_files_only=offline_only,
            )
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_id,
                cache_dir=str(self.config.models_dir),
                local_files_only=offline_only,
            )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)
            model.eval()
            version = self._get_hf_model_version(model_id)
            with self._lock:
                self._hf_models[model_id] = (tokenizer, model, version)
            return tokenizer, model, version
        except Exception as exc:
            raise RuntimeError(f"Failed to load model '{model_id}': {exc}") from exc

    def _run_opus_mt_chunks(
        self,
        *,
        chunks: list[str],
        model_id: str,
        prefix: str,
        offline_only: bool,
        return_alternatives: bool,
    ) -> tuple[str, float | None, list[str], str]:
        """Translate chunks using Helsinki-NLP OPUS-MT and collect real sequence scores."""
        import torch

        tokenizer, model, version = self._load_hf_seq2seq(model_id, offline_only)
        device = next(model.parameters()).device

        translated_chunks: list[str] = []
        seq_probs: list[float] = []
        alternatives: list[str] = []

        for idx, chunk in enumerate(chunks):
            input_text = f"{prefix}{chunk}" if prefix else chunk
            encoded = tokenizer(
                [input_text],
                return_tensors="pt",
                truncation=True,
                max_length=480,
                padding=True,
            ).to(device)

            want_alts = return_alternatives and len(chunks) == 1 and len(chunk) <= 250
            num_beams = 4
            num_ret = 3 if want_alts else 1
            # Scale generation budget with input length so multi-sentence
            # paragraphs are not truncated mid-way by OPUS-MT.
            token_budget = max(256, min(1024, int(len(chunk.split()) * 8) + 64))

            with torch.no_grad():
                outputs = model.generate(
                    **encoded,
                    max_new_tokens=token_budget,
                    num_beams=num_beams,
                    num_return_sequences=num_ret,
                    early_stopping=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            decoded = [
                tokenizer.decode(seq, skip_special_tokens=True).strip()
                for seq in outputs.sequences
            ]
            primary = decoded[0] if decoded else ""
            translated_chunks.append(primary)

            if want_alts and len(decoded) > 1:
                seen = {primary}
                for cand in decoded[1:]:
                    if cand and cand not in seen:
                        alternatives.append(cand)
                        seen.add(cand)

            seq_scores = getattr(outputs, "sequences_scores", None)
            if seq_scores is not None and len(seq_scores) > 0:
                # sequences_scores are length-penalized log-probabilities (<= 0)
                raw_logp = float(seq_scores[0].item())
                prob = max(0.0, min(1.0, math.exp(raw_logp)))
                seq_probs.append(prob)

        avg_prob = round(sum(seq_probs) / len(seq_probs), 4) if seq_probs else None
        return " ".join(c.strip() for c in translated_chunks if c.strip()).strip(), avg_prob, alternatives, version

    def _run_nllb_chunks(
        self,
        *,
        chunks: list[str],
        src_nllb: str,
        tgt_nllb: str,
        offline_only: bool,
        return_alternatives: bool,
    ) -> tuple[str, float | None, list[str], str]:
        """Translate chunks using NLLB-200 multilingual fallback."""
        import torch

        model_id = self.config.nllb_fallback_model
        tokenizer, model, version = self._load_hf_seq2seq(model_id, offline_only)
        device = next(model.parameters()).device

        if hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = src_nllb
        forced_bos = tokenizer.convert_tokens_to_ids(tgt_nllb)
        if forced_bos is None or forced_bos == tokenizer.unk_token_id:
            raise RuntimeError(f"Target language token '{tgt_nllb}' unsupported in NLLB tokenizer.")

        translated_chunks: list[str] = []
        seq_probs: list[float] = []
        alternatives: list[str] = []

        for chunk in chunks:
            encoded = tokenizer(
                [chunk],
                return_tensors="pt",
                truncation=True,
                max_length=480,
                padding=True,
            ).to(device)
            want_alts = return_alternatives and len(chunks) == 1 and len(chunk) <= 250
            num_ret = 3 if want_alts else 1
            token_budget = max(256, min(1024, int(len(chunk.split()) * 8) + 64))

            with torch.no_grad():
                outputs = model.generate(
                    **encoded,
                    forced_bos_token_id=forced_bos,
                    max_new_tokens=token_budget,
                    num_beams=4,
                    num_return_sequences=num_ret,
                    early_stopping=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            decoded = [
                tokenizer.decode(seq, skip_special_tokens=True).strip()
                for seq in outputs.sequences
            ]
            primary = decoded[0] if decoded else ""
            translated_chunks.append(primary)

            if want_alts and len(decoded) > 1:
                seen = {primary}
                for cand in decoded[1:]:
                    if cand and cand not in seen:
                        alternatives.append(cand)
                        seen.add(cand)

            seq_scores = getattr(outputs, "sequences_scores", None)
            if seq_scores is not None and len(seq_scores) > 0:
                prob = max(0.0, min(1.0, math.exp(float(seq_scores[0].item()))))
                seq_probs.append(prob)

        avg_prob = round(sum(seq_probs) / len(seq_probs), 4) if seq_probs else None
        return " ".join(c.strip() for c in translated_chunks if c.strip()).strip(), avg_prob, alternatives, version

    def _run_argos_chunks(
        self, *, chunks: list[str], src_code: str, tgt_code: str
    ) -> tuple[str, str]:
        """Translate offline using installed Argos Translate packages."""
        import os

        argos_dir = self.config.models_dir / "argos"
        argos_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("XDG_DATA_HOME", str(argos_dir))
        try:
            import argostranslate.translate as argos_translate
        except (ImportError, OSError, PermissionError) as exc:
            raise RuntimeError(f"Argos Translate is unavailable: {exc}") from exc

        installed_pairs = get_installed_argos_pairs()
        if (src_code, tgt_code) not in installed_pairs:
            # Check English pivot via Argos
            if src_code != "en" and tgt_code != "en" and (src_code, "en") in installed_pairs and ("en", tgt_code) in installed_pairs:
                mid, ver1 = self._run_argos_chunks(chunks=chunks, src_code=src_code, tgt_code="en")
                final_txt, ver2 = self._run_argos_chunks(
                    chunks=chunk_text(mid, self.config.chunk_max_chars),
                    src_code="en",
                    tgt_code=tgt_code,
                )
                return final_txt, f"{ver1}+{ver2}"
            raise RuntimeError(
                f"Argos Translate offline package for '{src_code} -> {tgt_code}' is not installed."
            )

        out = [argos_translate.translate(c, src_code, tgt_code).strip() for c in chunks]
        return "\n".join(out).strip(), "argos-local"

    def _validate_output(
        self, source_text: str, translated_text: str, source_lang: str, target_lang: str
    ) -> tuple[bool, str, float]:
        """Ensure we never silently return untranslated or corrupted text."""
        if not translated_text or not translated_text.strip():
            return False, "Translation engine produced empty output.", 0.0

        src_norm = source_text.strip().lower()
        tgt_norm = translated_text.strip().lower()
        alpha_words = [w for w in source_text.split() if any(ch.isalpha() for ch in w)]
        if source_lang != target_lang and len(alpha_words) >= 3 and src_norm == tgt_norm:
            return (
                False,
                "Translation output matched the untranslated source text; refusing to report success.",
                0.0,
            )

        script_ok, script_ratio = verify_target_script_presence(translated_text, target_lang)
        tgt_spec = get_language(target_lang)
        if tgt_spec and tgt_spec.script_name != "Latin" and len(alpha_words) >= 2 and not script_ok:
            return (
                False,
                f"Output did not contain expected {tgt_spec.script_name} script characters (ratio={script_ratio}).",
                script_ratio,
            )

        return True, "", script_ratio

    def _compute_confidence(
        self,
        *,
        source_text: str,
        translated_text: str,
        source_lang: str,
        target_lang: str,
        seq_score: float | None,
        detection_conf: float | None,
        script_ratio: float,
        roundtrip_similarity: float | None,
    ) -> ConfidenceReport:
        """Assemble an honest, transparent reliability indicator without fabricating metrics."""
        len_src = max(len(source_text.strip()), 1)
        len_tgt = len(translated_text.strip())
        length_ratio = round(len_tgt / len_src, 3)
        length_ok = 0.2 <= length_ratio <= 4.5
        non_identical = source_text.strip().lower() != translated_text.strip().lower()

        weighted_parts: list[tuple[float, float]] = []
        if seq_score is not None:
            weighted_parts.append((seq_score, 0.45))
        if detection_conf is not None:
            weighted_parts.append((detection_conf, 0.15))
        weighted_parts.append((script_ratio, 0.20))
        weighted_parts.append((1.0 if length_ok else 0.35, 0.10))
        if roundtrip_similarity is not None:
            weighted_parts.append((roundtrip_similarity, 0.25))

        if not weighted_parts:
            score = None
            label = "Unavailable"
        else:
            total_w = sum(w for _, w in weighted_parts)
            score = max(0.0, min(1.0, round(sum(v * w for v, w in weighted_parts) / total_w, 3)))
            if score >= 0.72:
                label = "High"
            elif score >= 0.48:
                label = "Moderate"
            else:
                label = "Low"

        signals = {
            "model_sequence_score": seq_score,
            "detection_confidence": detection_conf,
            "target_script_ratio": script_ratio,
            "length_ratio": length_ratio,
            "length_sanity_ok": length_ok,
            "non_identical_output": non_identical,
            "roundtrip_similarity": roundtrip_similarity,
        }
        explanation = (
            "Estimated reliability indicator derived from available model sequence scores, "
            "language detection confidence, target-script validation, length sanity, and "
            "optional round-trip consistency. This is an estimate, not a guarantee of translation accuracy."
        )
        return ConfidenceReport(score=score, label=label, signals=signals, explanation=explanation)

    def _attempt_roundtrip(
        self,
        *,
        translated_text: str,
        source_lang: str,
        target_lang: str,
        original_text: str,
        offline_only: bool,
    ) -> float | None:
        """Translate back to source_lang for round-trip consistency check if reverse model exists."""
        if len(original_text) > 500:
            return None
        tgt_spec = get_language(target_lang)
        if source_lang == "en" and tgt_spec and tgt_spec.opus_to_en:
            try:
                back_txt, _, _, _ = self._run_opus_mt_chunks(
                    chunks=chunk_text(translated_text, self.config.chunk_max_chars),
                    model_id=tgt_spec.opus_to_en,
                    prefix="",
                    offline_only=offline_only,
                    return_alternatives=False,
                )
                return normalized_text_similarity(original_text, back_txt)
            except Exception:
                return None
        return None

    def translate(
        self,
        text: str,
        *,
        source_lang: str = "auto",
        target_lang: str = "hi",
        backend_override: str | None = None,
        offline_override: bool | None = None,
        compute_roundtrip: bool | None = None,
        context_hint: str = "",
        paraphrase_idioms: bool = False,
        use_cache: bool = True,
    ) -> TranslationResult:
        """Translate text safely with detection, caching, fallback, and validation."""
        cleaned = (text or "").strip()
        if not cleaned:
            return TranslationResult(
                success=False,
                source_text="",
                translated_text="",
                source_lang=source_lang,
                target_lang=target_lang,
                error="Please enter text to translate.",
            )

        if len(cleaned) > self.config.max_text_chars:
            return TranslationResult(
                success=False,
                source_text=cleaned[:200],
                translated_text="",
                source_lang=source_lang,
                target_lang=target_lang,
                error=f"Input text exceeds maximum limit of {self.config.max_text_chars} characters.",
            )

        tgt_spec = get_language(target_lang)
        if not tgt_spec:
            return TranslationResult(
                success=False,
                source_text=cleaned,
                translated_text="",
                source_lang=source_lang,
                target_lang=target_lang,
                error=f"Unsupported target language '{target_lang}'.",
            )

        detected: DetectionResult | None = None
        effective_src = source_lang.strip().lower()
        if effective_src == "auto":
            detected = detect_language(cleaned, default_lang="en")
            effective_src = detected.lang_code
        src_spec = get_language(effective_src)
        if not src_spec:
            effective_src = "en"
            src_spec = get_language("en")

        context_insight = self.analyze_context(
            cleaned, context_hint=context_hint, paraphrase_idioms=paraphrase_idioms
        )
        # Surface uncertain auto-detection so the UI can warn the user
        if detected is not None and detected.confidence < 0.55:
            warn = (
                f"Language detection is uncertain ({detected.lang_code}, "
                f"{detected.confidence:.0%}, method={detected.method}). "
                "If the translation looks wrong, set Source Language manually and retry."
            )
            context_insight.context_note = (
                (context_insight.context_note + " " + warn).strip()
                if context_insight.context_note
                else warn
            )
        text_for_model = context_insight.applied_paraphrase or cleaned

        if effective_src == tgt_spec.code:
            return TranslationResult(
                success=False,
                source_text=cleaned,
                translated_text="",
                source_lang=effective_src,
                target_lang=tgt_spec.code,
                detected_lang=detected.lang_code if detected else None,
                detection_confidence=detected.confidence if detected else None,
                context_insight=context_insight,
                error=f"Source and target language are both {tgt_spec.name}. Choose a different target language.",
            )

        offline_only = self.config.offline_mode if offline_override is None else offline_override
        backend_pref = (backend_override or self.config.translation_backend).lower()
        do_roundtrip = (
            self.config.compute_roundtrip_default
            if compute_roundtrip is None
            else compute_roundtrip
        )

        # Determine primary model identifier for cache lookup
        primary_model_id = self._resolve_primary_model_id(
            src_code=effective_src,
            tgt_code=tgt_spec.code,
            backend_pref=backend_pref,
            offline_only=offline_only,
        )
        primary_version = (
            "argos-local"
            if primary_model_id == "argos-translate"
            else self._get_hf_model_version(primary_model_id)
        )

        if use_cache and self.cache is not None and not context_insight.applied_paraphrase:
            cached = self.cache.get(
                source_text=text_for_model,
                source_lang=effective_src,
                target_lang=tgt_spec.code,
                model_id=primary_model_id,
                model_version=primary_version,
            )
            if cached is not None:
                conf = ConfidenceReport(
                    score=cached.confidence_score,
                    label=cached.confidence_label or "Unavailable",
                    signals={"cache_hit": True, "hit_count": cached.hit_count},
                    explanation=cached.confidence_notes
                    or "Cached reliability estimate from original model run.",
                )
                return TranslationResult(
                    success=True,
                    source_text=cleaned,
                    translated_text=cached.translated_text,
                    source_lang=effective_src,
                    target_lang=tgt_spec.code,
                    detected_lang=detected.lang_code if detected else None,
                    detection_confidence=detected.confidence if detected else None,
                    model_id=cached.model_id,
                    model_version=cached.model_version,
                    backend=cached.backend,
                    from_cache=True,
                    confidence=conf,
                    alternatives=cached.alternatives,
                    context_insight=context_insight,
                    chunks_processed=len(chunk_text(text_for_model, self.config.chunk_max_chars)),
                )

        # Prefer sentence-sized chunks so OPUS-MT does not truncate mid-paragraph.
        # A single generate() call often drops later sentences on en-* models.
        import re as _re
        _sent_parts = [s.strip() for s in _re.split(r"(?<=[.!?।॥])\s+", text_for_model) if s.strip()]
        if len(_sent_parts) > 1 and all(len(s) <= self.config.chunk_max_chars for s in _sent_parts):
            chunks = _sent_parts
        else:
            chunks = chunk_text(text_for_model, self.config.chunk_max_chars)
        errors: list[str] = []

        # Ordered candidate execution strategy
        strategies = self._build_strategy_order(
            src_code=effective_src,
            tgt_code=tgt_spec.code,
            backend_pref=backend_pref,
            offline_only=offline_only,
        )

        for strategy in strategies:
            try:
                translated = ""
                seq_score: float | None = None
                alternatives: list[str] = []
                used_model_id = ""
                used_version = ""

                if strategy == "opus_mt":
                    translated, seq_score, alternatives, used_model_id, used_version = (
                        self._translate_via_opus(
                            chunks=chunks,
                            src_code=effective_src,
                            tgt_code=tgt_spec.code,
                            offline_only=offline_only,
                        )
                    )
                elif strategy == "nllb":
                    assert src_spec is not None
                    translated, seq_score, alternatives, used_version = self._run_nllb_chunks(
                        chunks=chunks,
                        src_nllb=src_spec.nllb_code,
                        tgt_nllb=tgt_spec.nllb_code,
                        offline_only=offline_only,
                        return_alternatives=True,
                    )
                    used_model_id = self.config.nllb_fallback_model
                elif strategy == "argos":
                    assert src_spec is not None
                    translated, used_version = self._run_argos_chunks(
                        chunks=chunks,
                        src_code=src_spec.argos_code,
                        tgt_code=tgt_spec.argos_code,
                    )
                    used_model_id = "argos-translate"
                else:
                    continue

                valid, val_err, script_ratio = self._validate_output(
                    text_for_model, translated, effective_src, tgt_spec.code
                )
                if not valid:
                    errors.append(f"{strategy} ({used_model_id}): {val_err}")
                    continue

                roundtrip_sim = (
                    self._attempt_roundtrip(
                        translated_text=translated,
                        source_lang=effective_src,
                        target_lang=tgt_spec.code,
                        original_text=text_for_model,
                        offline_only=offline_only,
                    )
                    if do_roundtrip
                    else None
                )
                conf = self._compute_confidence(
                    source_text=text_for_model,
                    translated_text=translated,
                    source_lang=effective_src,
                    target_lang=tgt_spec.code,
                    seq_score=seq_score,
                    detection_conf=detected.confidence if detected else None,
                    script_ratio=script_ratio,
                    roundtrip_similarity=roundtrip_sim,
                )

                if use_cache and self.cache is not None and not context_insight.applied_paraphrase:
                    self.cache.put(
                        source_text=text_for_model,
                        translated_text=translated,
                        source_lang=effective_src,
                        target_lang=tgt_spec.code,
                        model_id=used_model_id,
                        model_version=used_version,
                        backend=strategy,
                        confidence_score=conf.score,
                        confidence_label=conf.label,
                        confidence_notes=conf.explanation,
                        alternatives=alternatives,
                    )

                logger.info(
                    "Translation succeeded: %s -> %s via %s (%s, chunks=%d)",
                    effective_src,
                    tgt_spec.code,
                    strategy,
                    used_model_id,
                    len(chunks),
                )
                return TranslationResult(
                    success=True,
                    source_text=cleaned,
                    translated_text=translated,
                    source_lang=effective_src,
                    target_lang=tgt_spec.code,
                    detected_lang=detected.lang_code if detected else None,
                    detection_confidence=detected.confidence if detected else None,
                    model_id=used_model_id,
                    model_version=used_version,
                    backend=strategy,
                    from_cache=False,
                    confidence=conf,
                    alternatives=alternatives,
                    context_insight=context_insight,
                    chunks_processed=len(chunks),
                )
            except Exception as exc:
                errors.append(f"{strategy}: {exc}")

        combined_err = " | ".join(errors) if errors else "No translation backend available."
        logger.warning("Translation failed (%s -> %s): %s", effective_src, tgt_spec.code, combined_err)
        return TranslationResult(
            success=False,
            source_text=cleaned,
            translated_text="",
            source_lang=effective_src,
            target_lang=tgt_spec.code,
            detected_lang=detected.lang_code if detected else None,
            detection_confidence=detected.confidence if detected else None,
            context_insight=context_insight,
            chunks_processed=len(chunks),
            error=combined_err,
        )

    def _resolve_primary_model_id(
        self, *, src_code: str, tgt_code: str, backend_pref: str, offline_only: bool
    ) -> str:
        if backend_pref == "argos":
            return "argos-translate"
        if backend_pref == "nllb":
            return self.config.nllb_fallback_model
        tgt_spec = get_language(tgt_code)
        src_spec = get_language(src_code)
        if src_code == "en" and tgt_spec and tgt_spec.opus_from_en:
            return tgt_spec.opus_from_en
        if tgt_code == "en" and src_spec and src_spec.opus_to_en:
            return src_spec.opus_to_en
        if offline_only and ("en", tgt_code) in get_installed_argos_pairs():
            return "argos-translate"
        return self.config.nllb_fallback_model

    def _build_strategy_order(
        self, *, src_code: str, tgt_code: str, backend_pref: str, offline_only: bool
    ) -> list[str]:
        if backend_pref == "argos":
            return ["argos"]
        if backend_pref == "nllb":
            return ["nllb", "argos"] if offline_only else ["nllb", "opus_mt", "argos"]
        if backend_pref == "opus_mt":
            return ["opus_mt", "nllb", "argos"]
        # auto
        if offline_only:
            return ["opus_mt", "argos", "nllb"]
        if src_code != "en" and tgt_code != "en":
            return ["opus_mt", "nllb", "argos"]
        return ["opus_mt", "nllb", "argos"]

    def _translate_via_opus(
        self,
        *,
        chunks: list[str],
        src_code: str,
        tgt_code: str,
        offline_only: bool,
    ) -> tuple[str, float | None, list[str], str, str]:
        src_spec = get_language(src_code)
        tgt_spec = get_language(tgt_code)
        if not src_spec or not tgt_spec:
            raise RuntimeError("Invalid language pair for OPUS-MT.")

        if src_code == "en":
            if not tgt_spec.opus_from_en:
                raise RuntimeError(f"No OPUS-MT model mapped for en -> {tgt_code}.")
            txt, score, alts, ver = self._run_opus_mt_chunks(
                chunks=chunks,
                model_id=tgt_spec.opus_from_en,
                prefix=tgt_spec.opus_from_en_prefix,
                offline_only=offline_only,
                return_alternatives=True,
            )
            return txt, score, alts, tgt_spec.opus_from_en, ver

        if tgt_code == "en":
            if not src_spec.opus_to_en:
                raise RuntimeError(f"No OPUS-MT model mapped for {src_code} -> en.")
            txt, score, alts, ver = self._run_opus_mt_chunks(
                chunks=chunks,
                model_id=src_spec.opus_to_en,
                prefix="",
                offline_only=offline_only,
                return_alternatives=True,
            )
            return txt, score, alts, src_spec.opus_to_en, ver

        # Two-step pivot src -> en -> tgt
        if not src_spec.opus_to_en or not tgt_spec.opus_from_en:
            raise RuntimeError(f"OPUS-MT pivot unavailable for {src_code} -> {tgt_code}.")

        en_txt, score1, _, ver1 = self._run_opus_mt_chunks(
            chunks=chunks,
            model_id=src_spec.opus_to_en,
            prefix="",
            offline_only=offline_only,
            return_alternatives=False,
        )
        en_chunks = chunk_text(en_txt, self.config.chunk_max_chars)
        final_txt, score2, alts, ver2 = self._run_opus_mt_chunks(
            chunks=en_chunks,
            model_id=tgt_spec.opus_from_en,
            prefix=tgt_spec.opus_from_en_prefix,
            offline_only=offline_only,
            return_alternatives=True,
        )
        combined_score = (
            round((score1 * score2) ** 0.5, 4)
            if (score1 is not None and score2 is not None)
            else (score2 or score1)
        )
        return (
            final_txt,
            combined_score,
            alts,
            f"{src_spec.opus_to_en}->{tgt_spec.opus_from_en}",
            f"{ver1}+{ver2}",
        )
