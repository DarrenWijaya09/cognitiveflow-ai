import re
import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS_ID_EN = {
    "adalah", "merupakan", "terhadap", "melalui", "berdasarkan", "menunjukkan",
    "penelitian", "mahasiswa", "pembelajaran", "pengaruh", "signifikan", "tersebut",
    "sehingga", "dengan", "dalam", "untuk", "bahwa", "sebagai", "memiliki", "dapat",
    "antara", "secara", "menggunakan", "dilakukan", "diperoleh", "menjadi", "karena",
    "namun", "selain", "sangat", "lebih", "kurang", "banyak", "semua", "setiap",
    "through", "between", "during", "without", "within", "because", "however",
    "therefore", "according", "students", "learning", "research", "study", "results",
    "indicates", "significant", "positive", "negative", "process", "approach"
}

class AdaptiveNLPEngine:
    def __init__(self):
        print("Memuat model Sentence-Transformers (all-MiniLM-L6-v2)...")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        print("Model NLP siap digunakan.")

    def extract_text_from_pdf(self, pdf_bytes: bytes) -> str:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        full_text = []
        max_pages = min(len(doc), 40)  # Batasi maks 40 halaman agar latensi tetap < 2 detik

        for page_idx in range(max_pages):
            text = doc[page_idx].get_text("text")
            ref_match = re.search(r"\n(REFERENCES|References|DAFTAR PUSTAKA|Daftar Pustaka)\b", text)
            if ref_match:
                text = text[:ref_match.start()]
                if len(text.strip()) > 40:
                    full_text.append(text.strip())
                break
            text = re.sub(r"-\n", "", text)
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) > 40:
                full_text.append(text)

        joined = "\n\n".join(full_text)
        if "ABSTRAK" in joined and "ABSTRACT" in joined:
            joined = re.sub(r"ABSTRACT.*?(?=ABSTRAK)", "", joined, flags=re.DOTALL)
        return joined

    def split_sentences(self, text: str):
        protected = re.sub(r"\b(et al|dkk|dll|hlm|no|vol|fig|tab)\.", r"\1<DOT>", text, flags=re.IGNORECASE)
        raw_sentences = re.split(r'(?<=[.!?])\s+', protected.strip())
        clean = []
        for s in raw_sentences:
            s = s.replace("<DOT>", ".").strip()
            words = s.split()
            digit_ratio = sum(c.isdigit() for c in s) / max(len(s), 1)
            if (
                8 <= len(words) <= 45
                and digit_ratio < 0.12
                and len(s) > 0
                and s[0].isalpha()
                and not s.lower().startswith(("hal ini", "atas dasar ini", "sehubungan dengan hal"))
            ):
                clean.append(s)
        return clean

    def generate_adaptive_content(self, text: str, max_chunks: int = None):
        sentences = self.split_sentences(text)
        total_sent = len(sentences)

        if total_sent == 0:
            return {
                "total_sentences_analyzed": 0,
                "micro_chunks": ["Dokumen tidak memiliki cukup teks terstruktur (pastikan PDF bukan hasil scan gambar)."],
                "concept_graph": {"nodes": [], "edges": []},
                "active_quizzes": []
            }

        word_count = len(text.split())
        if max_chunks is None:
            if word_count < 400:
                target_chunks = min(5, total_sent)
                target_quizzes = min(3, total_sent)
            elif word_count < 1500:
                target_chunks = min(9, total_sent)
                target_quizzes = min(5, total_sent)
            else:
                target_chunks = min(15, total_sent)
                target_quizzes = min(7, total_sent)
        else:
            target_chunks = min(max_chunks, total_sent)
            target_quizzes = min(max(3, max_chunks // 2), total_sent)

        if total_sent > 120:
            step = total_sent / 120.0
            sampled_indices = [int(i * step) for i in range(120)]
            working_sentences = [sentences[i] for i in sampled_indices]
        else:
            working_sentences = sentences

        embeddings = self.embedder.encode(working_sentences)
        sim_matrix = cosine_similarity(embeddings)

        num_sections = min(target_chunks, len(working_sentences))
        section_size = max(1, len(working_sentences) // num_sections)

        selected_indices = []
        for sec in range(num_sections):
            start_idx = sec * section_size
            end_idx = len(working_sentences) if sec == num_sections - 1 else (sec + 1) * section_size
            section_slice = range(start_idx, end_idx)

            best_idx = None
            best_score = -1.0
            for idx in section_slice:
                local_centrality = float(sim_matrix[idx, start_idx:end_idx].sum())
                if selected_indices:
                    max_sim = max(float(sim_matrix[idx][s]) for s in selected_indices)
                    if max_sim > 0.80:
                        continue
                if local_centrality > best_score:
                    best_score = local_centrality
                    best_idx = idx

            if best_idx is not None:
                selected_indices.append(best_idx)

        selected_indices.sort()
        micro_chunks = [working_sentences[i] for i in selected_indices]

        nodes = []
        for rank, idx in enumerate(selected_indices):
            words = [
                w.strip(".,()[]\"':;") for w in working_sentences[idx].split()
                if len(w.strip(".,()[]\"':;")) > 4 and w.strip(".,()[]\"':;").lower() not in STOPWORDS_ID_EN
            ]
            keyword = " ".join(words[:3]).title() if len(words) >= 2 else f"Konsep {rank+1}"
            nodes.append({
                "id": f"node_{rank+1}",
                "label": keyword,
                "full_text": working_sentences[idx],
                "section": f"Bagian {rank+1}/{len(selected_indices)}",
                "importance": round(float(sim_matrix[idx].mean()), 3)
            })

        edges = []
        for i in range(len(selected_indices)):
            for j in range(i + 1, len(selected_indices)):
                idx_a, idx_b = selected_indices[i], selected_indices[j]
                weight = float(sim_matrix[idx_a][idx_b])
                if weight > 0.32:
                    edges.append({
                        "source": f"node_{i+1}",
                        "target": f"node_{j+1}",
                        "weight": round(weight, 2)
                    })

        # Filter kata kunci domain yang bermakna (bukan stopwords) untuk kuis Active Recall
        quiz_pool_indices = selected_indices[:target_quizzes]
        all_domain_words = list(dict.fromkeys([
            w.strip(".,()[]\"':;") for s in working_sentences for w in s.split()
            if len(w.strip(".,()[]\"':;")) >= 6
            and w.strip(".,()[]\"':;").isalpha()
            and w.strip(".,()[]\"':;").lower() not in STOPWORDS_ID_EN
        ]))

        active_quizzes = []
        for q_idx, sent_idx in enumerate(quiz_pool_indices):
            sent = working_sentences[sent_idx]
            candidates = [
                w.strip(".,()[]\"':;") for w in sent.split()
                if len(w.strip(".,()[]\"':;")) >= 6
                and w.strip(".,()[]\"':;").isalpha()
                and w.strip(".,()[]\"':;").lower() not in STOPWORDS_ID_EN
            ]
            if not candidates:
                continue

            # Pilih kata terpanjang / paling spesifik secara terminologi
            target_word = max(candidates, key=len)
            masked_q = re.sub(rf"\b{re.escape(target_word)}\b", "________", sent, count=1)

            distractors = [
                w for w in all_domain_words
                if w.lower() != target_word.lower() and w.lower() not in sent.lower()
            ]
            if len(distractors) >= 3:
                chosen_distractors = list(np.random.choice(distractors, size=3, replace=False))
            else:
                chosen_distractors = (distractors + ["Kognitif", "Afektif", "Validitas"])[:3]

            options = [target_word] + chosen_distractors
            np.random.shuffle(options)

            active_quizzes.append({
                "id": q_idx + 1,
                "section_ref": f"Bagian {q_idx + 1}",
                "question": masked_q,
                "options": options,
                "answer": target_word
            })

        return {
            "total_sentences_analyzed": total_sent,
            "micro_chunks": micro_chunks,
            "concept_graph": {"nodes": nodes, "edges": edges},
            "active_quizzes": active_quizzes
        }