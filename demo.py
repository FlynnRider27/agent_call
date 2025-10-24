"""
call_transcript_analysis.py

Purpose:
- Generate synthetic customer-agent call transcripts for retail purchase complaints.
- Summarize a transcript into one paragraph.
- Analyze customer sentiment throughout the call (per turn and overall).
- Analyze agent performance with heuristic metrics (empathy, resolution offers, response behavior).

Requirements:
- Python 3.8+
- pip install transformers sentencepiece torch numpy pandas rich
  (If you prefer CPU-only transformers, install the appropriate torch version.)

How it works (high-level):
1. You can generate synthetic transcripts with `generate_sample_transcript()` or
   supply your own transcript as a list of turns.
2. `summarize_transcript()` uses a Transformers summarization pipeline.
3. `analyze_sentiment()` runs sentence-level sentiment analysis across customer turns.
4. `evaluate_agent_performance()` computes heuristic scores for empathy, resolution,
   politeness, verbosity, and responsiveness.

Note: This is a pragmatic, explainable toolkit that uses pretrained models and
simple rule-based heuristics for agent evaluation. For production-grade scoring,
consider fine-tuning models on labeled customer-agent datasets.

"""

from typing import List, Dict, Tuple, Optional
import re
import random
import statistics
import math

# External libs
try:
    from transformers import pipeline
except Exception as e:
    pipeline = None

import pandas as pd

# ------------------------- Transcript data structure -------------------------
# A transcript is represented as a list of turns. Each turn is a dict:
# {"speaker": "customer" | "agent", "text": str, "timestamp": "HH:MM:SS" (optional)}


def generate_sample_transcript(seed: Optional[int] = 42) -> List[Dict]:
    """Generate a synthetic transcript for a purchase-complaint call."""
    random.seed(seed)
    customer_name = random.choice(["Alice", "Ravi", "Maria", "John"])
    product = random.choice(["wireless headphones", "coffee maker", "running shoes", "smartwatch"])
    issue_type = random.choice(["not working", "arrived damaged", "missing parts", "wrong size"])

    transcript = [
        {"speaker": "agent", "text": f"Hello, thank you for calling ShopLine. My name is Priya. How can I help today?", "timestamp": "00:00:01"},
        {"speaker": "customer", "text": f"Hi, I ordered a {product} last week and it {issue_type}. I'm really upset about this.", "timestamp": "00:00:10"},
        {"speaker": "agent", "text": "I\'m sorry to hear that — I understand how frustrating that must be. Can I get your order number so I can check the details?", "timestamp": "00:00:25"},
        {"speaker": "customer", "text": "Sure, it\'s ORD1234567. I was expecting it to work out of the box.", "timestamp": "00:00:40"},
        {"speaker": "agent", "text": "Thank you. One moment while I pull up your order.", "timestamp": "00:00:50"},
        {"speaker": "agent", "text": "I see your order — you purchased the {0} on Oct 15. Can you describe the problem in a little more detail?", "timestamp": "00:01:10"}.format(product),
        {"speaker": "customer", "text": "The left earcup makes a buzzing sound and sometimes cuts out. I tried charging it but it\'s the same.", "timestamp": "00:01:35"},
        {"speaker": "agent", "text": "Thanks for the info. I can offer a replacement or a refund. Which would you prefer?", "timestamp": "00:01:50"},
        {"speaker": "customer", "text": "I want a replacement. I need it for my daily commute.", "timestamp": "00:02:05"},
        {"speaker": "agent", "text": "Understood. I will initiate a replacement and we will send you a prepaid return label. You should receive the replacement within 5 business days. Is that okay?", "timestamp": "00:02:20"},
        {"speaker": "customer", "text": "Yes, that works. Also, will I get a refund if the replacement doesn't work?", "timestamp": "00:02:40"},
        {"speaker": "agent", "text": "If the replacement also has a fault, we can process a refund. I\'ll add a note on your case and expedite the review. Anything else I can assist with?", "timestamp": "00:02:55"},
        {"speaker": "customer", "text": "No, that\'s all. Thanks for your help.", "timestamp": "00:03:10"},
        {"speaker": "agent", "text": "You're welcome. I'm sorry again for the inconvenience. Have a good day.", "timestamp": "00:03:18"}
    ]
    return transcript


# ------------------------- Summarization -----------------------------------

def summarize_transcript(transcript: List[Dict], model_name: str = "facebook/bart-large-cnn") -> str:
    """Summarize the entire transcript into one paragraph.

    Uses a Hugging Face transformers summarization pipeline if available. Falls
    back to a simple extractive summary (top N sentences) otherwise.
    """
    full_text = "\n".join([f"{t['speaker'].upper()}: {t['text']}" for t in transcript])

    if pipeline is not None:
        try:
            summarizer = pipeline("summarization", model=model_name)
            # The summarizer can have max length limits; chunk if needed
            max_chunk = 800
            if len(full_text) <= max_chunk:
                summary = summarizer(full_text, max_length=130, min_length=30, do_sample=False)
                return summary[0]["summary_text"].strip()
            else:
                # naive chunking
                chunks = [full_text[i:i+max_chunk] for i in range(0, len(full_text), max_chunk)]
                small_summaries = [summarizer(c, max_length=80, min_length=20, do_sample=False)[0]["summary_text"] for c in chunks]
                joined = " ".join(small_summaries)
                final = summarizer(joined, max_length=130, min_length=30, do_sample=False)[0]["summary_text"]
                return final.strip()
        except Exception as e:
            # fallback
            pass

    # Simple extractive fallback: pick top 3 longest sentences
    sentences = re.split(r"(?<=[.!?])\\s+", full_text)
    sentences_sorted = sorted(sentences, key=lambda s: len(s), reverse=True)
    top3 = sentences_sorted[:3]
    return " ".join(top3).strip()


# ------------------------- Sentiment analysis -------------------------------

def analyze_sentiment(transcript: List[Dict], model_name: str = "distilbert-base-uncased-finetuned-sst-2-english") -> Dict:
    """Analyze sentiment for customer turns and produce timeline + aggregate.

    Returns a dict with per-turn sentiment, polarity scores and overall sentiment.
    """
    # Collect customer turns
    customer_turns = [(i, t) for i, t in enumerate(transcript) if t["speaker"] == "customer"]
    texts = [t[1]["text"] if isinstance(t, tuple) else t["text"] for t in customer_turns]

    results = []
    if pipeline is not None:
        try:
            sent_pipe = pipeline("sentiment-analysis", model=model_name)
            # run per customer turn
            for idx, turn in customer_turns:
                r = sent_pipe(turn["text"])[0]
                # r contains 'label' ('POSITIVE'/'NEGATIVE') and 'score'
                results.append({"turn_index": idx, "text": turn["text"], "label": r["label"], "score": float(r["score"])})
        except Exception as e:
            pipeline_local = None

    if not results:
        # Basic rule-based sentiment fallback using polarity words
        positive = set(["good", "great", "thank", "thanks", "ok", "okay", "happy"])
        negative = set(["not", "no", "bad", "upset", "angry", "frustrat", "disappoint", "wrong", "damage", "buzzing"])
        for idx, turn in customer_turns:
            txt = turn["text"].lower()
            posscore = sum(1 for w in positive if w in txt)
            negscore = sum(1 for w in negative if w in txt)
            if negscore > posscore:
                lab = "NEGATIVE"
                sc = min(0.99, 0.2 + 0.2 * (negscore - posscore))
            elif posscore > negscore:
                lab = "POSITIVE"
                sc = min(0.99, 0.2 + 0.2 * (posscore - negscore))
            else:
                lab = "NEUTRAL"
                sc = 0.6
            results.append({"turn_index": idx, "text": turn["text"], "label": lab, "score": sc})

    # Aggregate: compute weighted average (score positive as +, negative as -)
    numeric_scores = []
    for r in results:
        if r["label"] == "POSITIVE":
            numeric_scores.append(r["score"])
        elif r["label"] == "NEGATIVE":
            numeric_scores.append(-r["score"])
        else:
            numeric_scores.append(0.0)

    if numeric_scores:
        avg = sum(numeric_scores) / len(numeric_scores)
    else:
        avg = 0.0

    overall_label = "NEUTRAL"
    if avg >= 0.15:
        overall_label = "POSITIVE"
    elif avg <= -0.15:
        overall_label = "NEGATIVE"

    return {"per_turn": results, "overall_score": avg, "overall_label": overall_label}


# ------------------------- Agent performance --------------------------------

APOLOGY_PHRASES = [r"i'm sorry", r"i am sorry", r"sorry about", r"apologiz"]
EMPATHY_PHRASES = [r"i understand", r"that must be", r"i can imagine", r"i know how"]
RESOLUTION_KEYWORDS = [r"refund", r"replacement", r"exchange", r"return label", r"voucher", r"coupon", r"credit"]


def evaluate_agent_performance(transcript: List[Dict]) -> Dict:
    """Compute heuristic agent performance metrics.

    Metrics returned:
    - empathy_score (0-1): fraction of agent turns containing empathy/apology
    - resolution_score (0-1): presence & clarity of resolution offer
    - politeness_score (0-1): presence of polite markers (please, thank you, apologies)
    - responsiveness: ratio of agent turns to customer turns and avg response length
    - clarity_score: presence of confirmation/next steps language
    """
    agent_turns = [t for t in transcript if t["speaker"] == "agent"]
    customer_turns = [t for t in transcript if t["speaker"] == "customer"]

    n_agent = len(agent_turns)
    n_cust = len(customer_turns)

    # Empathy / apology
    emp_hits = 0
    for t in agent_turns:
        txt = t["text"].lower()
        if any(re.search(p, txt) for p in APOLOGY_PHRASES + EMPATHY_PHRASES):
            emp_hits += 1
    empathy_score = emp_hits / n_agent if n_agent else 0.0

    # Resolution offered
    res_hits = 0
    res_details = []
    for t in agent_turns:
        txt = t["text"].lower()
        hits = [k for k in RESOLUTION_KEYWORDS if re.search(k, txt)]
        if hits:
            res_hits += 1
            res_details.append({"text": t["text"], "keywords": hits})
    resolution_score = min(1.0, res_hits / 2.0)  # if offered at least twice => top score

    # Politeness: count please/thank you/welcome
    polite_markers = [r"please", r"thank you", r"thanks", r"you're welcome", r"you are welcome"]
    polite_hits = 0
    for t in agent_turns:
        txt = t["text"].lower()
        if any(re.search(p, txt) for p in polite_markers):
            polite_hits += 1
    politeness_score = polite_hits / n_agent if n_agent else 0.0

    # Responsiveness: average agent response length compared to customer
    agent_lens = [len(t["text"]) for t in agent_turns] if agent_turns else [0]
    cust_lens = [len(t["text"]) for t in customer_turns] if customer_turns else [0]
    avg_agent_len = statistics.mean(agent_lens) if agent_lens else 0
    avg_cust_len = statistics.mean(cust_lens) if cust_lens else 0
    length_ratio = (avg_agent_len / avg_cust_len) if avg_cust_len else 1.0
    responsiveness = 1.0 - (1.0 / (1.0 + math.log1p(length_ratio)))  # maps ratio to (0,1)

    # Clarity / next steps: look for 'replacement', 'within X days', 'return label', 'initiated', 'case'
    clarity_phrases = [r"within \\d+ business days", r"return label", r"i will initiate", r"i have initiated", r"you should receive", r"next steps", r"case"]
    clarity_hits = 0
    for t in agent_turns:
        txt = t["text"].lower()
        if any(re.search(p, txt) for p in clarity_phrases):
            clarity_hits += 1
    clarity_score = min(1.0, clarity_hits / 2.0)

    # Compose an overall numeric agent score (weighted)
    overall = (0.25 * empathy_score) + (0.30 * resolution_score) + (0.15 * politeness_score) + (0.15 * responsiveness) + (0.15 * clarity_score)

    return {
        "n_agent_turns": n_agent,
        "n_customer_turns": n_cust,
        "empathy_score": round(empathy_score, 3),
        "resolution_score": round(resolution_score, 3),
        "politeness_score": round(politeness_score, 3),
        "responsiveness": round(responsiveness, 3),
        "clarity_score": round(clarity_score, 3),
        "overall_score": round(overall, 3),
        "resolution_details": res_details
    }


# ------------------------- Utilities ---------------------------------------

def transcript_to_dataframe(transcript: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(transcript)
    # Ensure columns exist
    if "timestamp" not in df.columns:
        df["timestamp"] = None
    return df


# ------------------------- Example run ------------------------------------
if __name__ == "__main__":
    print("Generating sample transcript...\n")
    tr = generate_sample_transcript()

    print("Transcript: \n")
    for t in tr:
        print(f"[{t.get('timestamp','')}] {t['speaker'].upper()}: {t['text']}")

    print("\nSummarizing...\n")
    summary = summarize_transcript(tr)
    print("ONE-PARAGRAPH SUMMARY:\n", summary)

    print("\nAnalyzing sentiment...\n")
    sent = analyze_sentiment(tr)
    print("Overall sentiment:", sent["overall_label"], "(score=", round(sent["overall_score"], 3), ")")
    print("Per-customer-turn sentiment:")
    for r in sent["per_turn"]:
        print(f" - turn {r['turn_index']}: {r['label']} (score={r['score']:.3f}) -> {r['text']}")

    print("\nEvaluating agent performance...\n")
    agent_eval = evaluate_agent_performance(tr)
    for k, v in agent_eval.items():
        if k != "resolution_details":
            print(f"{k}: {v}")
    print("Resolution offers found:")
    for d in agent_eval["resolution_details"]:
        print(" -", d)

    # Optional: present as a DataFrame
    df = transcript_to_dataframe(tr)
    print("\nTranscript DataFrame head:\n", df.head().to_string(index=False))

    print("\nDone.")
