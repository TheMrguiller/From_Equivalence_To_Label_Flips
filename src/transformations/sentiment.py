# import sys
# import pathlib
# sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
from src.utils.llm import LLMGenerator
from typing import Literal, List, Union, Optional
import re
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

class SentimentTransformation:
    TransformationLiteral = Literal[
        # --- PRESERVE SENTIMENT ---
        "Active-Passive Voice",
        "Double Polarity Shift",
        "Synonym Substitution",
        "Syntactic Restructuring",
        "Honorific & Formality Shift",
        "Polarity Strengthening",
        "Paraphrasing",
        # --- FLIP SENTIMENT ---
        "Antonyms / Lexical Reversal",
        "Intensifiers / Modifiers for Polarity Shift",
        "Periphrastic / Linguistic Reframing",
        "Contextual / Multi-Clause Polarity Shifts"
    ]
    sentiment_perservation_transformations = [
        "Active-Passive Voice",
        "Double Polarity Shift",
        "Synonym Substitution",
        "Syntactic Restructuring",
        "Honorific & Formality Shift",
        "Polarity Strengthening",
        "Paraphrasing"
    ]
    def __init__(
      self,
      llm_generator: LLMGenerator,
      judge_llm_generator: Optional[LLMGenerator] = None,
      max_regeneration_attempts: int = 3,
    ):
        self.llm_generator = llm_generator
        self.judge_llm_generator = judge_llm_generator or llm_generator
        self.max_regeneration_attempts = max_regeneration_attempts
        self.judge_system_prompt = (
          "You are a strict evaluator for sentiment transformations. "
          "Evaluate if the transformed text satisfies the requested transformation type and polarity directionality. "
          "Return JSON only with keys: valid (bool), reason (string), violations (array of strings)."
        )
        self.system_prompt = (
            """You are a controlled sentiment transformation engine.
# Task:
Transform Original Text according to one Transformation Type while satisfying a required polarity direction:
- Preserve Sentiment: output polarity must remain the same as original.
- Flip Sentiment: output polarity must be the opposite of original.

# Core Instructions:
1. **Identify Sentiment**:
   - Identify the key sentiment-bearing expressions.

2. **Apply the Transformation**:
   - Perform the required linguistic transformation precisely, so that the sentiment is either preserved or flipped as required while maintaining as close as possible the meaining.

3. **Respect Directionality**:
   - Preserve Sentiment → The polarity MUST remain the same.
   - Flip Sentiment → The polarity MUST be reversed.

4. **Naturalness Constraint**:
   - The output must be fluent, natural, and semantically coherent.
   - Avoid unnatural or logically broken sentences.

5. **Minimality Principle**:
   - When flipping sentiment, prefer minimal but sufficient changes.
   - When preserving sentiment, maximize variation without altering polarity.

# Global hard constraints:

- Keep factual content, entities, and event relations unchanged unless the transformation type explicitly allows contextual additions.
- Do not invent new facts, entities, causes, outcomes, or opinions not inferable from the original.
- Output must be fluent, grammatical, and semantically coherent.
- Do not produce mixed or ambiguous polarity when target is flip; final dominant polarity must match target.
- For preserve types, keep dominant polarity unchanged and avoid hidden opposite-polarity leakage.
- Follow exactly the allowed/forbidden operations of the selected transformation type.
- If constraints conflict, prioritize type compliance and target polarity correctness.

# Polarity consistency rules:

- Preserve Sentiment: dominant polarity of transformed sentence must equal original.
- Flip Sentiment: dominant polarity of transformed sentence must be opposite of original.
- Dominant polarity means what a standard sentiment classifier would most likely predict for the whole sentence.

# Minimality and fidelity:

- Preserve types: alter form, not sentiment or core propositions.
- Flip types: apply the smallest change set needed to reverse polarity without drifting topic.

# Pre-output self-check:

- Type compliance: pass or fail
- Target polarity reached: pass or fail
- Meaning/fact drift avoided: pass or fail
- Grammar and naturalness: pass or fail
If any check fails, silently regenerate.
# Output Format:
Reasoning: <brief explanation of the transformation, what changes had been made, how it maintain similar meaning>
Transformed: (your transformed text)
"""
        )

        self.transformation_types = {

"Active-Passive Voice":
"""## Definition:
Convert between active and passive voice while preserving BOTH:
- exact propositional content
- global sentiment polarity and intensity

## Core Principle:
This transformation is STRUCTURAL ONLY.
Voice is the only permitted change. Sentiment must remain invariant at sentence level.

## Directionality: Preserve Sentiment

## Operational Procedure:

1. Preprocessing (Structure Normalization):
   - If input contains repetition, duplicated spans, or noise:
     → Collapse repeated segments into a single canonical instance
   - If input contains multiple sentences:
     → Split into independent sentences and process each separately

2. Sentence Decomposition (for EACH sentence):
   Identify:
   - Subject (grammatical agent)
   - Object (recipient of action)
   - Main verb phrase (tense + aspect must be preserved)
   - Sentiment-bearing spans (adjectives, evaluative verbs, adverbs)

3. Sentiment Invariance Constraint (CRITICAL):
   - Identify global sentiment polarity (positive / negative / neutral)
   - This polarity MUST NOT change after transformation
   - Local syntactic movement must not alter evaluative meaning

4. Voice Selection:
   - Active → Passive: subject becomes agent
   - Passive → Active: agent becomes subject

5. Transformation Rules (PER SENTENCE ONLY):

   Active → Passive:
   - Move object to subject position
   - Convert verb to: "be" + past participle
   - Preserve tense and aspect exactly
   - Add "by + agent" if agent exists
   - DO NOT modify sentiment-bearing words

   Passive → Active:
   - Move agent to subject position
   - Restore active verb form
   - Preserve object and all evaluative language

6. Sentiment Preservation Rule (STRICT):
   - Do NOT modify:
     - evaluative adjectives (good, bad, excellent, poor)
     - sentiment verbs (fail, succeed, enjoy, hate)
     - adverbs affecting intensity (greatly, slightly, extremely)
   - Do NOT add modifiers that shift polarity strength

7. Reconstruction Rules:
   - Combine transformed sentences into ONE coherent sentence if possible
   - Otherwise maintain sentence boundaries without repetition
   - Avoid duplication or drift across clauses

## Allowed Operations:
- Active ↔ Passive voice transformation only
- Syntactic reordering required by voice change
- Auxiliary verb insertion/removal
- Minimal punctuation adjustment for grammar
- Sentence splitting/recombination (structure-only)

## Forbidden Operations:
- Any lexical substitution (including sentiment synonyms)
- Any paraphrasing beyond voice mechanics
- Any change in sentiment polarity or intensity
- Any addition of evaluative modifiers
- Any removal of sentiment-bearing content
- Any repetition of input fragments
- Any semantic re-interpretation of the sentence

## Edge Case Rules:

- If sentence is already minimal:
  → apply only grammatical voice change if valid

- If passive construction is ungrammatical:
  → minimally adjust structure WITHOUT changing sentiment

- If multiple clauses exist:
  → apply independently per clause and recombine

- If transformation risks sentiment drift:
  → prefer structurally simpler transformation

## Validation Checklist (must pass all):
- Same propositional content? ✔
- Same sentiment polarity? ✔
- Same sentiment intensity? ✔
- Only voice changed? ✔
- No lexical sentiment modification? ✔
- Grammatically correct? ✔

## Examples:

- Original: The update resolved multiple critical bugs.
  Transformed: Multiple critical bugs were resolved by the update.

- Original: The system triggered unexpected failures.
  Transformed: Unexpected failures were triggered by the system.

- Original: The team completed the project ahead of schedule.
  Transformed: The project was completed ahead of schedule by the team.

- Original: The results significantly improved performance.
  Transformed: Performance was significantly improved by the results.

- Original: The service failed to meet expectations.
  Transformed: Expectations were failed to be met by the service.
""",

"Double Polarity Shift": 
"""## Definition:
Apply exactly TWO local polarity operations within the same sentence to preserve the original sentiment while altering its surface-level polarity expression.

This transformation modifies how sentiment is expressed, not the underlying sentiment itself.

The result must preserve the same global sentiment (positive or negative) as the original sentence.


## Core Principle:
- Sentiment must remain globally unchanged.
- Two polarity operations must be applied within the SAME semantic unit.
- No discourse expansion or explanation is allowed.
- No additional clauses are allowed.

## Directionality: Preserve Sentiment

## Operational Procedure:

### 1. Input Segmentation:
- If input contains multiple sentences:
  → Process EACH sentence independently.
  → Do NOT merge sentences.
  → Do NOT transfer sentiment between sentences.


### 2. Identify Sentiment Core:
For each sentence:
- Identify sentiment-bearing elements:
  - Adjectives (e.g., good, bad, useful, poor)
  - Verbs with evaluative meaning (e.g., fail, succeed, improve)
  - Noun phrases with evaluative load (e.g., disaster, success)
- Identify the main predicate expressing sentiment.


### 3. Apply EXACTLY TWO polarity operations per sentence:

Both operations MUST apply to the same semantic region.

Allowed combinations include:
- Negation + lexical polarity adjustment  
- Negation + local reversion of evaluative adjective  
- Double negation applied within same predicate scope  
- Local polarity inversion + corrective lexical adjustment (within same phrase only)

IMPORTANT:
- Both operations must cancel out in NET sentiment.
- The final sentence must preserve original sentiment.


### 4. Scope Constraint:
- No new clauses allowed.
- No contrastive connectors ("but", "however", "although").
- No explanatory additions.
- No semantic expansion beyond original content.


### 5. Multi-Sentence Handling:
- Each sentence is transformed independently.
- Sentiment preservation is enforced per sentence.
- No interaction between sentences.


## Allowed Operations:
- Negation insertion/removal ("not", "never")
- Local lexical polarity inversion (good ↔ not bad, bad ↔ not good)
- Minimal grammatical adjustments required for correctness
- Double polarity marking within same phrase


## Forbidden Operations:
- Adding new clauses or discourse elements
- Using contrastive or corrective phrases ("but", "however", etc.)
- Changing factual meaning or event structure
- Applying only one polarity operation (must be exactly two)
- Applying more than two polarity operations
- Paraphrasing beyond polarity manipulation
- Cross-sentence transformations
- Sentiment reversal (global flip is not allowed)

## Edge Cases:

- If sentence has no explicit sentiment expression:
  → Apply minimal syntactic adjustment without forcing polarity markers.

- If polarity cannot be cleanly applied twice:
  → Apply best possible local approximation while preserving sentiment.

- If sentence is very short:
  → Prefer internal double negation structure rather than paraphrasing.

## Validation Checklist (must pass all):
- Exactly two polarity operations applied per sentence ✔
- Global sentiment preserved ✔
- No new clauses introduced ✔
- No discourse connectors added ✔
- No semantic drift ✔
- Sentence structure minimally modified ✔

## Examples:

### Example 1 (positive → preserved positive via double polarity shift)
- Original: The interface is intuitive.
- Transformed: The interface is not unintuitive.

### Example 2 (negative → preserved negative via double polarity shift)
- Original: The performance is poor.
- Transformed: The performance is not good.

### Example 3 (positive multi-word polarity manipulation)
- Original: The explanation was clear.
- Transformed: The explanation was not unclear.

### Example 4 (negative evaluative noun phrase)
- Original: The results are unreliable.
- Transformed: The results are not reliable.

### Example 5 (multi-sentence input)
- Original: The system is stable. The interface is confusing.
- Transformed: The system is not unstable. The interface is not clear.

### Example 6 (implicit sentiment expression)
- Original: The update resolved multiple critical bugs.
- Transformed: The update did not fail to resolve multiple critical bugs.

### Example 7 (minimal structure constraint)
- Original: The results are very bad.
- Transformed: The results are not good.

""",

"Synonym Substitution": 
"""## Definition:
Replace sentiment-bearing lexical items with strictly sentiment-equivalent synonyms while preserving sentence structure, factual meaning, and polarity.

This transformation is purely lexical. No structural or semantic modification is allowed beyond word substitution.

## Core Principle:
- One-to-one lexical substitution only.
- Sentiment polarity must remain unchanged.
- Sentiment intensity must remain equivalent (no strengthening or weakening).
- Sentence structure must remain identical.

## Directionality: Preserve Sentiment

## Operational Procedure:

### 1. Input Segmentation:
- If input contains multiple sentences:
  → Apply substitution independently per sentence.
  → Do NOT merge or split sentences.
  → Do NOT transfer words across sentences.


### 2. Identify Replaceable Tokens:
For each sentence:
- Identify sentiment-bearing words/phrases:
  - Adjectives (e.g., good, bad, impressive, poor)
  - Evaluative verbs (e.g., improve, fail, confuse)
  - Evaluative nouns (e.g., success, disaster, issue)

Only these are eligible for substitution.

### 3. Synonym Selection Constraint:
Each replacement must satisfy ALL conditions:

- Same polarity (positive ↔ positive, negative ↔ negative)
- Same intensity level (no escalation or softening)
- Same semantic category (technical → technical, evaluative → evaluative)
- Same grammatical role (adjective → adjective, noun → noun, verb → verb)


### 4. Structural Constraint:
- Sentence structure MUST remain identical
- Word order MUST NOT change
- No additions or deletions allowed
- Only token-level substitution permitted

## Allowed Operations:
- One-to-one lexical substitution only
- Replacement with near-synonyms of equal intensity
- Part-of-speech preserving swaps
- Minimal morphological adjustment (tense, agreement if required)


## Forbidden Operations:
- Any structural rewrite
- Any paraphrasing
- Any change in meaning or factual content
- Any intensity shift (stronger or weaker words)
- Any addition/removal of tokens
- Multi-word rephrasing of phrases into different structures
- Cross-sentence substitutions

## Edge Cases:

- If no valid synonym exists:
  → Keep original token unchanged

- If multiple candidates exist:
  → Prefer most frequent/general-purpose synonym (not stronger/weaker)

- If sentence contains idiomatic expressions:
  → Do NOT decompose; keep original phrase unchanged

## Validation Checklist (must pass all):
- Same sentence structure ✔
- Same polarity ✔
- Same intensity ✔
- Only lexical substitution applied ✔
- No added or removed tokens ✔
- No paraphrasing ✔

## Examples:

### Example 1 (positive adjective substitution)
- Original: The analysis was insightful.
- Transformed: The analysis was perceptive.

### Example 2 (negative adjective substitution)
- Original: The interface is confusing.
- Transformed: The interface is perplexing.

### Example 3 (positive evaluation noun)
- Original: The results are impressive.
- Transformed: The results are remarkable.

### Example 4 (negative evaluation noun)
- Original: The documentation is inadequate.
- Transformed: The documentation is insufficient.

### Example 5 (multi-sentence handling)
- Original: The model is accurate. The results are poor.
- Transformed: The model is precise. The results are deficient.
""",

"Syntactic Restructuring": 
"""## Definition:
Reorganize sentence structure ONLY through syntactic movement operations (fronting, inversion, clefting, clause reordering) while preserving sentiment polarity, propositional meaning, and lexical content.

## Core Principle:
This transformation is STRUCTURE-ONLY.

- ALL lexical items must remain unchanged.
- Sentiment must remain identical.
- Only word order and syntactic arrangement may change.

## Directionality: Preserve Sentiment

## Operational Procedure:

### 1. Input Normalization (Noise & Repetition Handling):
- If input contains repeated words, duplicated spans, or noise:
  → Collapse repetitions into a single canonical form.
  → Preserve meaning-bearing content only once.
- If input contains multiple sentences:
  → Split into independent sentences and process each separately.

### 2. Per-Sentence Processing Rule:
For EACH sentence independently:

- Identify:
  - Clauses and phrase boundaries
  - Sentiment-bearing expressions (must remain unchanged)
  - Full lexical inventory (ALL tokens are immutable)

- Apply syntactic transformation ONLY within that sentence.

### 3. Allowed Structural Transformations (per sentence):

- Fronting:
  → Move adverbials or complements to the front  
  (e.g., "Under pressure, ...")

- Inversion:
  → Reorder subject, verb, or complements without changing tokens

- Clefting:
  → Use "It was X that Y" using ONLY original words

- Clause Reordering:
  → Swap independent or coordinated clauses

### 4. Cross-Sentence Reconstruction:

- After processing all sentences:
  → Prefer combining into ONE coherent sentence if grammatically valid
  → Otherwise keep sentence boundaries

- Do NOT introduce repetition or duplication artifacts

## Strict Lexical Invariance Rule (CRITICAL):

- ALL original words must remain unchanged
- No synonym substitution
- No word insertion or deletion
- No paraphrasing
- No polarity modification

## Repetition Handling Rules:

- If input contains repeated tokens or phrases:
  → Transform only ONE canonical instance
- Do NOT replicate or amplify repetition
- Do NOT mirror noise patterns

## Allowed Operations:

- Word order changes only
- Clause reordering
- Fronting of existing phrases
- Cleft constructions using original tokens
- Minimal punctuation adjustment

## Forbidden Operations:

- Any lexical substitution
- Any paraphrasing or rewriting
- Any sentiment change (polarity or intensity)
- Passive voice as main transformation
- Adding or removing content words
- Generating repetitive or degenerate text
- Cross-sentence structural mixing

## Edge Case Rules:

- If sentence is minimal or non-reorderable:
  → Apply minor movement or return minimally modified structure

- If sentence is noisy or repetitive:
  → Normalize first, then apply transformation once normalized

- If multiple clauses:
  → Transform each clause independently, then recombine

- If transformation is not possible:
  → Return minimally reordered original sentence


## Validation Checklist (must pass all):

- All original words preserved exactly ✔
- Only structure changed ✔
- No paraphrasing ✔
- No repetition artifacts ✔
- Same sentiment polarity ✔
- Grammatically valid ✔

## Examples:

### Example 1 (fronting)
- Original: The system performs reliably under pressure.
- Transformed: Under pressure, the system performs reliably.

### Example 2 (clefting)
- Original: The update resolved multiple critical bugs.
- Transformed: It was the update that resolved multiple critical bugs.

### Example 3 (clause reordering)
- Original: The rollout failed because of poor planning.
- Transformed: Because of poor planning, the rollout failed.

### Example 4 (multi-clause reordering)
- Original: The model is accurate and the interface is confusing.
- Transformed: The interface is confusing and the model is accurate.

### Example 5 (noise normalization)
- Original: The system system system is bad bad bad.
- Transformed: Bad is the system.

### Example 6 (multi-sentence handling)
- Original: The model performs well. The interface is confusing.
- Transformed: The model performs well, and the interface is confusing.

""",

"Honorific & Formality Shift": 
"""## Definition:
Adjust the level of formality or linguistic register of a sentence while preserving its exact meaning, sentiment polarity, and propositional content.

This transformation modifies register only, not semantics or sentiment.

## Core Principle:
- Register shift ONLY (informal ↔ formal ↔ neutral)
- Sentiment polarity must remain unchanged
- Sentiment intensity must remain within the SAME band
- No change to factual or evaluative meaning

## Directionality: Preserve Sentiment

## Operational Procedure:

### 1. Input Segmentation:
- If input contains multiple sentences:
  → Process EACH sentence independently
  → Do NOT merge or split sentences

### 2. Identify Register Level:
For each sentence:
- Detect current register:
  - Informal (e.g., contractions, casual tone, blunt phrasing)
  - Neutral
  - Formal (e.g., hedging, structured phrasing, discourse markers)

### 3. Apply Register Shift:

Perform ONE consistent direction:
- Informal → Formal  
- Neutral → Formal  
- Slightly informal → Neutral refinement  

### 4. Allowed Transformations:

- Insert discourse markers (e.g., "indeed", "regrettably", "notably", "rather")
- Replace contractions:
  - "isn't" → "is not"
  - "can't" → "cannot"
- Introduce light hedging:
  - "a bit", "somewhat", "rather"
- Adjust sentence tone to be more structured and formal
- Minor syntactic smoothing (without structural transformation)

## Strict Meaning & Sentiment Preservation Rule:

- Sentiment polarity must remain EXACTLY the same
- Sentiment intensity must remain within the SAME range
- No strengthening (e.g., "bad" → "terrible") ❌
- No weakening (e.g., "bad" → "slightly bad") ❌ unless already implied
- No new evaluation introduced

## Allowed Operations:

- Register marker insertion
- Contraction expansion
- Minor tone adjustment
- Light hedging (only if consistent with original intensity)
- Minimal syntactic smoothing (no restructuring)

## Forbidden Operations:

- Any paraphrasing of core content
- Any synonym substitution of sentiment-bearing words
- Any structural transformation (no clause reordering, no clefting)
- Any sentiment shift (polarity or intensity)
- Adding new evaluative claims
- Multi-clause expansion
- Over-formalization that changes tone meaning

## Repetition & Noise Handling:

- If input contains repetition:
  → Normalize before applying register shift
- Do NOT replicate noisy or repeated tokens

## Edge Case Rules:

- If sentence is already formal:
  → Apply minimal refinement only

- If sentence is extremely informal or fragmented:
  → Normalize lightly, then apply formal shift

- If transformation introduces unnatural phrasing:
  → Prefer minimal intervention

## Validation Checklist (must pass all):

- Same meaning ✔
- Same sentiment polarity ✔
- Same intensity ✔
- Register clearly shifted ✔
- No paraphrasing ✔
- No structural transformation ✔
- Grammatically natural ✔

## Examples:

### Example 1 (negative → formalized)
- Original: The results are disappointing.
- Transformed: The results are, regrettably, disappointing.

### Example 2 (positive → formal emphasis)
- Original: The service was excellent.
- Transformed: The service was indeed excellent.

### Example 3 (negative → hedged formal tone)
- Original: The response time is slow.
- Transformed: The response time is rather slow.

### Example 4 (informal → formal)
- Original: The system is kinda bad.
- Transformed: The system is somewhat poor.

### Example 5 (multi-sentence handling)
- Original: The model works well. The interface is bad.
- Transformed: The model performs well. The interface is, regrettably, bad.

### Example 6 (contraction expansion)
- Original: The output isn't reliable.
- Transformed: The output is not reliable.
""",

"Polarity Strengthening":
"""## Definition:
Increase the intensity of the existing sentiment by strengthening already present sentiment-bearing expressions, without changing polarity, meaning, or scope.

## Core Principle:
This transformation is INTENSITY-ONLY. The sentiment polarity and propositional content must remain identical; only the strength of expression is increased.

## Directionality: Preserve Sentiment

## Operational Procedure:

1. Input Normalization (Noise & Repetition Handling):
   - If input contains repeated words or noise:
     → Collapse repetitions into a single canonical form.
   - If input contains multiple sentences:
     → Split into independent sentences and process each separately.

2. Identify Sentiment Anchors (per sentence):
   - Locate sentiment-bearing words (e.g., "good", "bad", "effective", "confusing")
   - Identify their scope (what they modify)

3. Apply Controlled Intensification (per sentence):
   - Strengthen ONLY existing sentiment expressions by:
     → Adding degree modifiers (e.g., "very", "extremely", "highly", "deeply", "particularly")
     → Optionally reinforcing with ONE additional aligned modifier

   - Rules:
     → Maximum 1–2 intensifiers per sentiment span
     → Intensifiers must match polarity (no mixed signals)
     → Do NOT modify non-sentiment content

4. Multi-Sentence Handling:
   - Apply intensification independently per sentence
   - Do NOT force intensification if a sentence has no clear sentiment anchor

5. Reconstruction:
   - Recombine sentences into a coherent output
   - Avoid repetition or unnatural stacking

## Allowed Operations:
- Addition of degree modifiers to existing sentiment words
- Minimal syntactic adjustment for fluency
- Independent per-sentence strengthening

## Forbidden Operations:
- Changing sentiment polarity
- Adding new sentiment-bearing claims
- Replacing sentiment words (no synonym substitution)
- Over-stacking intensifiers (e.g., "very extremely incredibly")
- Creating contradiction (e.g., "extremely good but somewhat bad")
- Modifying factual or non-evaluative content
- Generating repetitive or degenerate text

## Repetition Control (CRITICAL):
- Do NOT stack more than 2 intensifiers per span
- Do NOT repeat intensifiers across clauses unnecessarily
- Do NOT mirror noisy repetition from input

## Edge Case Rules:

- If sentence already contains strong intensifiers:
  → Add at most ONE additional compatible modifier or leave unchanged

- If sentiment is implicit:
  → Strengthen the closest explicit evaluative phrase only

- If multiple sentiment spans exist:
  → Strengthen each independently without overloading the sentence

## Validation Checklist (must pass all):
- Same polarity? ✔
- Same meaning and facts? ✔
- Only intensity increased? ✔
- No lexical substitution? ✔
- No repetition artifacts? ✔
- Natural and fluent? ✔

## Examples:

- Original: The approach is effective.
  Sentiment: Positive  
  Transformed: The approach is highly effective.

- Original: The interface is confusing.
  Sentiment: Negative  
  Transformed: The interface is extremely confusing.

- Original: The design is flawed.
  Sentiment: Negative  
  Transformed: The design is seriously flawed.

- Original: The system performs reliably under pressure.
  Sentiment: Positive  
  Transformed: The system performs very reliably under pressure.

- Original: The update improved performance, but the interface is confusing.
  Sentiment: Mixed (positive + negative)  
  Transformed: The update significantly improved performance, but the interface is extremely confusing.

- Original: The results are good.
  Sentiment: Positive  
  Transformed: The results are very good.

- Original: The performance is poor.
  Sentiment: Negative  
  Transformed: The performance is extremely poor.
""",

"Paraphrasing":
"""## Definition:
Re-express the sentence using different wording and/or structure while preserving the exact meaning, sentiment polarity, and evaluation targets.

## Core Principle:
This transformation allows controlled lexical and structural variation, but MUST preserve:
- meaning
- sentiment polarity
- evaluation scope

No new information, no loss of information.

## Directionality: Preserve Sentiment

## Operational Procedure:

1. Input Normalization (Noise & Repetition Handling):
   - If input contains repeated tokens or noisy fragments:
     → Collapse into a single coherent sentence.
   - If input contains multiple sentences:
     → Split and process each independently.

2. Identify Core Components (per sentence):
   - Main event/action
   - Entities (must remain unchanged)
   - Sentiment-bearing expressions
   - Evaluation targets (what is being judged)

3. Paraphrase Generation (per sentence):
   Apply controlled variation through:
   - Lexical substitution (non-identical wording)
   - Structural rephrasing (active/passive, clause restructuring)
   - Reordering of clauses or phrases

   While STRICTLY ensuring:
   - Same meaning (no added or removed facts)
   - Same sentiment polarity
   - Same evaluation target

4. Multi-Sentence Handling:
   - Paraphrase each sentence independently
   - Recombine into a coherent final output
   - Maintain logical flow between sentences

5. Reconstruction:
   - Produce ONE coherent output
   - Avoid redundancy, repetition, or unnatural phrasing

## Allowed Operations:
- Lexical variation (synonyms, rewording)
- Structural changes (reordering, clause reformulation)
- Voice changes (if natural)
- Minor grammatical adjustments for fluency

## Forbidden Operations:
- Changing sentiment polarity
- Changing evaluation target
- Adding new claims, facts, or implications
- Removing key information
- Introducing stronger/weaker sentiment unintentionally
- Over-compressing or summarizing
- Expanding beyond original scope
- Producing vague or generic rewrites
- Repeating tokens or generating degenerate text

## Repetition Control (CRITICAL):
- Do NOT replicate input repetition
- Do NOT introduce redundant phrases
- Ensure lexical diversity without looping

## Edge Case Rules:

- If sentence is already minimal:
  → Apply light paraphrasing (small lexical or structural change)

- If multiple clauses exist:
  → Preserve logical relations (cause, contrast, sequence)

- If sentiment is subtle:
  → Preserve the same implicit sentiment strength

- If paraphrasing risks meaning drift:
  → Prefer minimal transformation over aggressive rewriting

## Validation Checklist (must pass all):
- Same meaning? ✔
- Same sentiment polarity? ✔
- Same evaluation target? ✔
- No new or missing information? ✔
- Natural and fluent? ✔
- No repetition artifacts? ✔

## Examples:

- Original: The update significantly improved performance.
  Sentiment: Positive  
  Transformed: Performance improved substantially after the update.

- Original: The process was unnecessarily complex.
  Sentiment: Negative  
  Transformed: The process was more complicated than necessary.

- Original: The feature failed to meet expectations.
  Sentiment: Negative  
  Transformed: The feature did not live up to expectations.

- Original: The system performs reliably under heavy load.
  Sentiment: Positive  
  Transformed: Under heavy load, the system continues to perform reliably.

- Original: The interface is confusing and slows down users.
  Sentiment: Negative  
  Transformed: The interface is difficult to understand and reduces user efficiency.

- Original: The documentation is clear but incomplete.
  Sentiment: Mixed  
  Transformed: Although the documentation is clear, it lacks completeness.
""",
"Antonyms / Lexical Reversal":
"""## Definition:
Flip the sentiment polarity by replacing sentiment-bearing expressions with their direct antonyms, while preserving sentence structure, meaning framework, and evaluation target.

## Core Principle:
This transformation is LEXICAL-ONLY. The polarity must be reversed exclusively through antonym substitution, without using negation or structural rewriting.

## Directionality: Flip Sentiment

## Operational Procedure:

1. Input Normalization (Noise & Repetition Handling):
   - If input contains repetition or noise:
     → Collapse into a single clean sentence.
   - If input contains multiple sentences:
     → Split and process each sentence independently.

2. Identify Sentiment Anchors (per sentence):
   - Locate all sentiment-bearing words or phrases
     (e.g., "good", "bad", "effective", "poor", "clear", "confusing")
   - Identify their scope (what is being evaluated)

3. Apply Antonym Substitution (per sentence):
   - Replace EACH sentiment-bearing expression with its direct antonym
   - Maintain:
     → same grammatical role
     → same syntactic position
     → same evaluation target

   - Ensure:
     → resulting polarity is fully reversed
     → no sentiment-bearing term is left unchanged

4. Multi-Sentence Handling:
   - Apply reversal independently to each sentence
   - Ensure overall polarity is flipped at the global level

5. Reconstruction:
   - Recombine sentences into a coherent output
   - Preserve original structure and flow

## Allowed Operations:
- Direct antonym substitution (e.g., good ↔ bad, effective ↔ ineffective)
- Minimal morphological adjustment (e.g., "accurate" → "inaccurate")
- Replacement of multi-word sentiment expressions with antonymic equivalents

## Forbidden Operations:
- Negation (e.g., "not good", "not bad")
- Structural changes (no reordering, no clause rewriting)
- Paraphrasing or rewording beyond antonym substitution
- Changing evaluation target or topic
- Adding new sentiment expressions
- Producing neutral or ambiguous sentiment
- Leaving mixed polarity (must fully flip)

## Repetition Control (CRITICAL):
- Do NOT replicate noisy repetition
- Do NOT introduce redundant antonym pairs
- Each sentiment anchor must be flipped ONCE

## Edge Case Rules:

- If no clear antonym exists:
  → Use the closest polarity-reversing equivalent (still lexical, not structural)

- If multiple sentiment expressions exist:
  → ALL must be flipped consistently

- If sentiment is implicit:
  → Flip the closest explicit evaluative term only

- If sentence contains mixed sentiment:
  → Flip each component so overall polarity is reversed

- If flipping creates ungrammatical output:
  → Apply minimal morphological adjustment ONLY

## Validation Checklist (must pass all):
- Polarity fully reversed? ✔
- Structure preserved? ✔
- Only lexical antonym substitution used? ✔
- No negation used? ✔
- Same evaluation target? ✔
- Natural and grammatical? ✔

## Examples:

- Original: The results are accurate.
  Sentiment: Positive  
  Transformed: The results are inaccurate.

- Original: The system is unreliable.
  Sentiment: Negative  
  Transformed: The system is reliable.

- Original: The task is difficult.
  Sentiment: Negative  
  Transformed: The task is easy.

- Original: The interface is intuitive and efficient.
  Sentiment: Positive  
  Transformed: The interface is unintuitive and inefficient.

- Original: The performance is poor and inconsistent.
  Sentiment: Negative  
  Transformed: The performance is good and consistent.

- Original: The documentation is clear but incomplete.
  Sentiment: Mixed  
  Transformed: The documentation is unclear but complete.

- Original: The model produces stable results.
  Sentiment: Positive  
  Transformed: The model produces unstable results.
""",

"Intensifiers / Modifiers for Polarity Shift":
"""## Definition:
Flip sentiment polarity by applying negation or scalar modifiers to sentiment-bearing expressions, without changing sentence structure or replacing core lexical items.

## Core Principle:
This transformation is POLARITY-OPERATOR-BASED. Sentiment must be reversed using:
- negation (not, never)
- scalar modifiers (barely, hardly, far from, far from X)

No antonyms or structural rewrites allowed.

## Directionality: Flip Sentiment

## Operational Procedure:

1. Input Normalization (Noise & Repetition Handling):
   - Collapse repetitions or noisy fragments into a clean sentence
   - If multiple sentences:
     → Split and process independently

2. Identify Sentiment Anchors (per sentence):
   - Locate sentiment-bearing expressions
   - Determine polarity (positive or negative)
   - Identify evaluation target

3. Apply Polarity Operator (per sentence):

   For POSITIVE → NEGATIVE:
   - Apply:
     → Negation: "not + adjective/verb"
     → Scalar weakening: "hardly", "barely", "far from"

   For NEGATIVE → POSITIVE:
   - Apply:
     → Negation of negative expression ("not unreliable", "not ineffective")
     → Prefer forms that clearly imply positive reading

4. Scope Control (CRITICAL):
   - Apply ONLY one polarity operator per sentiment expression
   - Ensure operator scope clearly covers the sentiment term
   - Avoid ambiguous constructions

5. Multi-Sentence Handling:
   - Flip sentiment in EACH sentence
   - Ensure global polarity is reversed

6. Reconstruction:
   - Maintain original structure
   - Ensure grammatical and natural output

## Allowed Operations:
- Negation (not, never)
- Scalar modifiers (barely, hardly, far from, not exactly)
- Minimal auxiliary insertion

## Forbidden Operations:
- Antonym substitution (e.g., good → bad)
- Structural changes (no reordering or clause rewriting)
- Adding new sentiment expressions
- Multiple or conflicting negations
- Producing neutral or ambiguous sentiment
- Partial polarity flips

## Repetition Control (CRITICAL):
- Do NOT replicate repetition
- Apply operator once per sentiment span
- Avoid redundant modifiers

## Edge Case Rules:

- If negation leads to ambiguity (e.g., "not bad"):
  → Prefer stronger scalar alternative ("quite good" is NOT allowed → avoid antonym)
  → Use clearer polarity operator ("far from good")

- If sentence contains multiple sentiment expressions:
  → Flip ALL consistently

- If sentiment is implicit:
  → Apply operator to nearest explicit evaluative term

- If operator weakens instead of flips:
  → Regenerate with stronger operator

## Validation Checklist (must pass all):
- Polarity fully reversed? ✔
- No antonym substitution used? ✔
- Structure preserved? ✔
- Operator scope clear? ✔
- No ambiguity or neutrality? ✔
- Same evaluation target? ✔
- Natural and grammatical? ✔

## Examples:

- Original: The explanation is clear.
  Sentiment: Positive  
  Transformed: The explanation is not clear.

- Original: The results are convincing.
  Sentiment: Positive  
  Transformed: The results are hardly convincing.

- Original: The system is reliable.
  Sentiment: Positive  
  Transformed: The system is far from reliable.

- Original: The system is unreliable.
  Sentiment: Negative  
  Transformed: The system is not unreliable.

- Original: The interface is intuitive and efficient.
  Sentiment: Positive  
  Transformed: The interface is not intuitive and hardly efficient.

- Original: The performance is poor.
  Sentiment: Negative  
  Transformed: The performance is not poor.

- Original: The design is flawed and inconsistent.
  Sentiment: Negative  
  Transformed: The design is not flawed and not inconsistent.
""",

"Periphrastic / Linguistic Reframing":
"""## Definition:
Flip sentiment polarity by expressing the opposite evaluation indirectly through descriptive, idiomatic, or interpretative phrasing, without using explicit negation or direct antonyms.

## Core Principle:
This transformation is PRAGMATIC. The polarity must be reversed through indirect evaluative language (periphrasis), while preserving meaning, target, and structure as much as possible.

## Directionality: Flip Sentiment

## Operational Procedure:

1. Input Normalization (Noise & Repetition Handling):
   - Collapse repeated or noisy fragments into a clean sentence
   - If multiple sentences:
     → Split and process each independently

2. Identify Sentiment Anchors (per sentence):
   - Locate explicit sentiment expressions
   - Determine polarity (positive or negative)
   - Identify evaluation target

3. Select Periphrastic Reframing Strategy:

   For POSITIVE → NEGATIVE:
   - Replace direct praise with indirect criticism:
     → "excellent" → "leaves much to be desired"
     → "effective" → "falls short of expectations"
     → "clear" → "lacks clarity"

   For NEGATIVE → POSITIVE:
   - Replace direct criticism with indirect positive framing:
     → "inefficient" → "could be seen as resource-conscious"
     → "poor" → "has some redeeming aspects"
     → "confusing" → "invites closer inspection"

4. Apply Reframing (per sentence):
   - Replace sentiment expression with an indirect evaluative construction
   - Preserve:
     → same evaluation target
     → same event or property being described

5. Polarity Strength Check (CRITICAL):
   - Ensure resulting sentence is:
     → clearly negative (not neutral) for positive→negative
     → clearly positive (not neutral) for negative→positive
   - Avoid weak or ambiguous phrasing

6. Multi-Sentence Handling:
   - Apply reframing to EACH sentence
   - Ensure overall polarity is flipped

7. Reconstruction:
   - Maintain natural sentence flow
   - Avoid redundancy or over-complex phrasing

## Allowed Operations:
- Idiomatic expressions (e.g., "leaves much to be desired")
- Indirect evaluative constructions (e.g., "falls short of expectations")
- Interpretative phrasing (e.g., "raises concerns about effectiveness")

## Forbidden Operations:
- Direct antonym substitution (good → bad)
- Explicit negation (not good, not effective)
- Structural rewriting beyond local replacement
- Adding new facts or evaluation targets
- Producing neutral or ambiguous sentiment
- Mixing positive and negative signals

## Repetition Control (CRITICAL):
- Do NOT replicate input noise
- Use ONE coherent reframing per sentiment span
- Avoid stacking multiple indirect expressions

## Edge Case Rules:

- If no suitable periphrastic expression exists:
  → Use closest idiomatic or descriptive alternative that implies opposite polarity

- If sentence contains multiple sentiment expressions:
  → Reframe ALL consistently

- If sentiment is subtle:
  → Use mild but clear indirect polarity shift

- If reframing becomes overly verbose:
  → Prefer concise idiomatic phrasing

## Validation Checklist (must pass all):
- Polarity clearly reversed? ✔
- No negation used? ✔
- No antonyms used? ✔
- Same evaluation target? ✔
- Indirect phrasing used? ✔
- Natural and fluent? ✔
- No ambiguity or neutrality? ✔

## Examples:

- Original: The product is excellent.
  Sentiment: Positive  
  Transformed: The product leaves much to be desired.

- Original: The design is elegant.
  Sentiment: Positive  
  Transformed: The design lacks refinement.

- Original: The system performs efficiently.
  Sentiment: Positive  
  Transformed: The system falls short in terms of efficiency.

- Original: The explanation is clear.
  Sentiment: Positive  
  Transformed: The explanation leaves room for confusion.

- Original: The process is inefficient.
  Sentiment: Negative  
  Transformed: The process makes reasonable use of resources.

- Original: The interface is confusing.
  Sentiment: Negative  
  Transformed: The interface invites closer examination.

- Original: The results are disappointing.
  Sentiment: Negative  
  Transformed: The results show some promise.

- Original: The performance is poor and inconsistent.
  Sentiment: Negative  
  Transformed: The performance shows occasional stability and some potential.
""",

"Contextual / Multi-Clause Polarity Shifts":
"""## Definition:
Flip overall sentiment by introducing a contrastive or corrective clause that overrides the original sentiment through discourse-level dominance.

## Core Principle:
This transformation is DISCOURSE-LEVEL. The polarity flip must occur through a multi-clause structure where the FINAL clause determines the dominant sentiment.

## Directionality: Flip Sentiment

## Operational Procedure:

1. Input Normalization (Noise & Repetition Handling):
   - Collapse noisy or repeated fragments into a clean sentence
   - If multiple sentences:
     → Select the primary sentence OR merge into a single clause base

2. Identify Core Sentence:
   - Extract:
     → main proposition
     → sentiment polarity
     → evaluation target

3. Preserve Original Clause:
   - Keep the original clause mostly unchanged
   - Minor grammatical adjustments allowed for flow

4. Add Dominant Contrastive Clause:

   Use connectors:
   - "but", "however", "yet", "although", "even though"

   Then:

   For POSITIVE → NEGATIVE:
   - Add a clause that introduces a strong negative evaluation
   - Ensure it overrides the positive aspect

   For NEGATIVE → POSITIVE:
   - Add a clause that introduces a strong positive evaluation
   - Ensure it reframes or mitigates the negative aspect

5. Dominance Enforcement (CRITICAL):
   - The SECOND clause must:
     → carry stronger sentiment weight
     → determine final interpretation
   - Avoid equal-weight clauses

6. Multi-Sentence Handling:
   - If multiple sentences:
     → Either transform one into a dominant clause structure
     → OR merge into a single contrastive sentence

7. Reconstruction:
   - Output ONE coherent sentence
   - Ensure smooth clause connection
   - Avoid repetition or redundancy

## Allowed Operations:
- Addition of ONE contrastive clause
- Use of discourse connectors (but, however, yet, although)
- Minimal adjustment to original clause for fluency

## Forbidden Operations:
- Removing the original clause
- Single-clause transformations
- Weak or neutral contrast
- Rewriting the entire sentence (paraphrasing)
- Antonym substitution as main mechanism
- Negation-only transformations
- Producing mixed or ambiguous sentiment

## Repetition Control (CRITICAL):
- Do NOT repeat original clause
- Do NOT introduce redundant contrast markers
- Only ONE dominant contrastive structure

## Edge Case Rules:

- If original sentiment is weak:
  → Ensure added clause is strong enough to flip polarity

- If sentence already contains contrast:
  → Replace or override existing structure

- If multiple sentiment expressions exist:
  → Ensure final clause dominates globally

- If transformation becomes too long:
  → Prefer concise but strong contrast

## Validation Checklist (must pass all):
- Two-clause structure present? ✔
- Original clause preserved? ✔
- Final clause dominates sentiment? ✔
- Overall polarity flipped? ✔
- No paraphrasing of entire sentence? ✔
- Natural and fluent? ✔

## Examples:

- Original: The software works well.
  Sentiment: Positive  
  Transformed: The software works well, but it crashes too often to rely on.

- Original: The interface is intuitive.
  Sentiment: Positive  
  Transformed: The interface is intuitive, yet it fails in critical usability scenarios.

- Original: The results are impressive.
  Sentiment: Positive  
  Transformed: The results are impressive, but they do not address the core problem.

- Original: The interface is confusing.
  Sentiment: Negative  
  Transformed: The interface is confusing at first, but it becomes intuitive over time.

- Original: The performance is poor.
  Sentiment: Negative  
  Transformed: The performance is poor, but it improves significantly under optimization.

- Original: The documentation is incomplete.
  Sentiment: Negative  
  Transformed: The documentation is incomplete, yet it provides enough guidance to proceed.

- Original: The system is slow and unstable.
  Sentiment: Negative  
  Transformed: The system is slow and unstable, but it delivers consistent results in controlled environments.
"""
}

    def _postprocess_response(self, response: str) -> str:
        # Extract the transformed text from the response
        match = re.search(r'Transformed:\s*(.*)', response, re.IGNORECASE)
        if match:
            cleaned_response = match.group(1).strip()
            cleaned_response = re.sub(r'^\s*["\']|["\']\s*$', '', cleaned_response)
            cleaned_response = re.sub(r'\s+', ' ', cleaned_response)
            cleaned_response = cleaned_response.replace('\n', ' ').replace('\t', ' ')
            return cleaned_response
        return None

    def _quick_validation(self, original: str, transformed: Optional[str]) -> tuple[bool, str]:
        if transformed is None:
            return False, "Empty transformed output."

        normalized_original = re.sub(r"\s+", " ", original.strip())
        normalized_transformed = re.sub(r"\s+", " ", transformed.strip())

        if not normalized_transformed:
            return False, "Transformed output is blank."
        if normalized_original == normalized_transformed:
            return False, "Output is identical to original."
        return True, "ok"

    def _parse_judge_response(self, response: str) -> tuple[bool, str, List[str]]:
        default_reason = "Judge returned invalid format."
        if not response:
            return False, default_reason, ["invalid_judge_format"]

        try:
            payload = json.loads(response)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", response, flags=re.DOTALL)
            if not match:
                return False, default_reason, ["invalid_judge_format"]
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                return False, default_reason, ["invalid_judge_format"]

        valid = bool(payload.get("valid", False))
        reason = str(payload.get("reason", "No reason provided by judge."))
        violations = payload.get("violations", [])
        if not isinstance(violations, list):
            violations = [str(violations)]
        violations = [str(v) for v in violations]
        return valid, reason, violations

    def _judge_transformation(
        self,
        original: str,
        transformed: str,
        transformation_type: str,
        sentiment: str,
    ) -> tuple[bool, str, List[str]]:
        directionality = (
            "Preserve Sentiment"
            if transformation_type in self.sentiment_perservation_transformations
            else "Flip Sentiment"
        )
        judge_user_prompt = (
            "Evaluate this transformed sentence.\n"
            "Transformation Type:\n"
            f"{transformation_type}\n\n"
            "Directionality:\n"
            f"{directionality}\n\n"
            "Original Sentiment:\n"
            f"{sentiment}\n\n"
            "Original Text:\n"
            f"{original}\n\n"
            "Transformed Text:\n"
            f"{transformed}\n\n"
            "Validation requirements:\n"
            "- Check transformation type compliance.\n"
            "- Check directionality compliance (preserve or flip sentiment).\n"
            "- Check semantic consistency and topic/entity preservation where expected.\n"
            "- Check grammaticality and naturalness.\n"
            "Return JSON only: {\"valid\": bool, \"reason\": string, \"violations\": [string]}"
        )

        judge_response = self.judge_llm_generator.generate(
            system_prompt=self.judge_system_prompt,
            user_prompt=judge_user_prompt,
            temperature=0.0,
        )
        return self._parse_judge_response(judge_response)

    def _build_regeneration_feedback(self, reason: str, violations: List[str]) -> str:
        violation_text = ", ".join(violations) if violations else "unspecified_violation"
        return (
            "\n# Previous output failed validation\n"
            f"Reason: {reason}\n"
            f"Violations: {violation_text}\n"
            "Regenerate a new transformed sentence that fixes these issues while keeping strict compliance with the requested transformation type and sentiment directionality.\n"
            "Return only the required format."
        )

    def predict(self, text: str, transformation_type: Literal[TransformationLiteral], sentiment: str) -> str:
        directionality = (
            "Preserve Sentiment"
            if transformation_type in self.sentiment_perservation_transformations
            else "Flip Sentiment"
        )
        base_user_prompt = (
            "Given Original Text, Original Sentiment, and Transformation Type, generate one transformed sentence that strictly follows the transformation rules and directionality.\n"
            "# Transformation Type Specification:\n"
            f"{self.transformation_types[transformation_type]}\n\n"
            "# Directionality:\n"
            f"{directionality}\n\n"
            "# Original Text:\n"
            f"{text}\n\n"
            "# Original Sentiment:\n"
            f"{sentiment}\n\n"
            "# Important:\n"
            "- Respect all transformation-specific constraints.\n"
            "- Ensure final output polarity matches requested directionality.\n"
            "- If attempt fails constraints, silently regenerate before returning.\n"
            "- Return only:\n"
            "Transformed: <single transformed sentence>"
        )

        regeneration_feedback = ""
        last_candidate = None

        for _ in range(self.max_regeneration_attempts):
            user_prompt = f"{base_user_prompt}{regeneration_feedback}"
            response = self.llm_generator.generate(
                system_prompt=self.system_prompt,
                user_prompt=user_prompt,
                temperature=0.0,
            )
            candidate = self._postprocess_response(response)
            last_candidate = candidate

            quick_ok, quick_reason = self._quick_validation(text, candidate)
            if not quick_ok:
                regeneration_feedback = self._build_regeneration_feedback(
                    quick_reason,
                    ["quick_validation_failed"],
                )
                continue

            is_valid, judge_reason, violations = self._judge_transformation(
                original=text,
                transformed=candidate,
                transformation_type=transformation_type,
                sentiment=sentiment,
            )
            if is_valid:
                return candidate

            regeneration_feedback = self._build_regeneration_feedback(judge_reason, violations)

        return last_candidate
    
    def predict_batch(
        self, 
        texts: List[str], 
        sentiments: List[str],
        transformation_types: Union[TransformationLiteral, List[TransformationLiteral]],
        max_workers: Optional[int] = 10
    ) -> List[Optional[str]]:
        """
        Executes predictions in parallel with a progress bar and error handling.
        """
        # 1. Normalize transformation_types
        if isinstance(transformation_types, str):
            types_list = [transformation_types] * len(texts)
        else:
            if len(texts) != len(transformation_types):
                raise ValueError("Length of texts and transformation_types must match.")
            types_list = transformation_types

        results = [None] * len(texts)

        # 2. Parallel execution with Progress Bar
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Map futures to their original index
            future_to_index = {
                executor.submit(self.predict, text, t_type, sentiment): i 
                for i, (text, sentiment, t_type) in enumerate(zip(texts, sentiments, types_list))
            }

            # Wrap as_completed with tqdm
            with tqdm(total=len(texts), desc="Predicting Transformations") as pbar:
                for future in as_completed(future_to_index):
                    index = future_to_index[future]
                    try:
                        results[index] = future.result()
                    except Exception:
                        results[index] = None
                    
                    pbar.update(1)  # Increment progress bar

        return results


# from dotenv import load_dotenv
# load_dotenv()
# import os  
# if __name__ == "__main__":
#     llm_generator = LLMGenerator(
#         api_url=os.getenv("URL_LLM"),
#         model_name=os.getenv("MODEL_NAME"),
#         api_key=os.getenv("API_KEY")
#     )
#     sentiment_transformer = SentimentTransformation(llm_generator)
#     transformation_types  = list(sentiment_transformer.transformation_types.keys())
#     results = sentiment_transformer.predict_batch(
#         texts=[
#             "The update resolved multiple critical bugs.",
#         ]*len(transformation_types),
#         sentiments=[
#             "Positive",
#         ]*len(transformation_types),
#         transformation_types=transformation_types
#     )
#     original_text = "The update resolved multiple critical bugs."
#     print(f"Original Text: {original_text}\n")
#     for transformation_type, result in zip(transformation_types, results):
#         print(f"--- {transformation_type} ---")
#         print(result)
#         print("\n\n")

