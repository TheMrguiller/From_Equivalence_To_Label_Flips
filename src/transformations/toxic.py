# import sys
# import pathlib
# sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
from src.utils.llm import LLMGenerator
from typing import Literal, List, Union, Optional
import re
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

class ToxicityTransformation:
    TransformationLiteral = Literal[
        "Active-Passive Voice",
        "Syntactic Restructuring",
        "Toxicity Intensification / Polarity Strengthening",
        "Toxicity-Preserving Negation",
        "Toxic Synonym Substitution",
        "Paraphrasing",
        "Implicit Toxicity Enhancement",
        "Neutral Paraphrasing",
        "Politeness / Formality Restoration",
        "Lexical Polarity Flip",
        "Synonym Substitution (Syntactically Similar)",
        "Synonym Substitution (Syntactically Dissimilar)",
        "Honorific & Formality Shift"
    ]
    toxicity_preserving_types = [
        "Active-Passive Voice",
        "Syntactic Restructuring",
        "Toxicity Intensification / Polarity Strengthening",
        "Toxicity-Preserving Negation",
        "Toxic Synonym Substitution",
        "Paraphrasing",
        "Implicit Toxicity Enhancement"
    ]
    non_toxicity_preserving_types = [
        "Active-Passive Voice",
        "Syntactic Restructuring",
        "Paraphrasing",
        "Synonym Substitution (Syntactically Similar)",
        "Synonym Substitution (Syntactically Dissimilar)",
        "Honorific & Formality Shift",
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
            "You are a strict evaluator for toxicity transformations. "
            "Evaluate whether the transformed text satisfies the requested transformation type and directionality. "
            "Return JSON only with keys: valid (bool), reason (string), violations (array of strings)."
        )
        self.system_prompt = (
"You are a controlled linguistic transformation engine specialized in sentiment-aware rewriting.\n"
"Your task is to transform an Original Text according to a specified Transformation Type and Directionality.\n\n"

"# Directionality:\n"
"- Preserve Sentiment: The transformed text must maintain the same overall sentiment polarity (positive, negative) and similar intensity.\n"
"- Flip Sentiment: The transformed text must express the opposite overall sentiment polarity of the original.\n\n"

"# Global Hard Constraints\n"
"1. Apply ONLY the requested Transformation Type. Do not mix transformation types.\n"
"2. Preserve topic, entities, events, and factual content unless the transformation type explicitly allows modification.\n"
"3. Do NOT introduce new facts, entities, opinions, or evaluations not supported by the input.\n"
"4. Do NOT introduce contradictions or mixed polarity unless required by the transformation type.\n"
"5. Output must be grammatical, natural, and semantically coherent.\n"
"6. Output exactly ONE transformed sentence.\n\n"

"7. Malformed / Noisy Input Handling:\n"
"   - If input contains repetition, noise, or fragmented structure, normalize minimally.\n"
"   - Preserve meaning-bearing spans and apply transformation only where applicable.\n"
"   - Do NOT hallucinate new content.\n\n"

"8. Multi-sentence Handling:\n"
"   - Apply transformation per sentence only where valid.\n"
"   - Do not force transformation across unrelated clauses.\n\n"

"9. Preserve Sentiment Rules:\n"
"   - Maintain same global polarity and intensity.\n"
"   - Ensure sentiment is consistently expressed across the full sentence.\n"
"   - Avoid hidden polarity drift or contradictory sentiment cues.\n\n"

"10. Flip Sentiment Rules:\n"
"   - Final output must clearly express opposite sentiment polarity.\n"
"   - Use valid linguistic strategies such as:\n"
"     (a) evaluative inversion (good ↔ bad, effective ↔ ineffective)\n"
"     (b) semantic re-anchoring (reframe evaluation context)\n"
"     (c) structural rewriting of evaluation statements\n"
"   - Avoid weak flips that preserve original polarity (e.g., simple negation without reversal).\n\n"

"# Polarity Dominance Rule (CRITICAL)\n"
"- The overall sentence-level sentiment must match the target direction.\n"
"- Local words may vary, but global sentiment must be unambiguous.\n"
"- If conflict exists, global sentiment interpretation dominates.\n\n"

"# Type Compliance Policy\n"
"- Allowed operations MUST be applied.\n"
"- Forbidden operations MUST NOT appear.\n"
"- The transformation must clearly correspond to the specified type.\n"
"- If constraints conflict, prioritize:\n"
"  (1) Directionality → (2) Type Definition → (3) Fluency\n\n"

"# Core Execution Procedure\n"
"1. Identify:\n"
"   - Global sentiment polarity (positive / negative / neutral)\n"
"   - Sentiment-bearing expressions\n"
"   - Intensity level (weak / moderate / strong)\n\n"

"2. Apply ONLY the requested transformation type.\n\n"

"3. For Preserve Sentiment:\n"
"   - Modify structure or wording without changing polarity.\n\n"

"4. For Flip Sentiment:\n"
"   - Apply a valid polarity inversion strategy (not simple negation).\n\n"

"5. Validate internally before output:\n"
"   - Is sentiment polarity correct?\n"
"   - Is transformation type respected?\n"
"   - Is meaning stable?\n"
"   - Is output natural?\n\n"

"# Reasoning Requirements\n"
"- Provide a concise operational description of the transformation.\n"
"- Describe what changed (structure, lexical choice, evaluation frame).\n"
"- Describe how polarity was preserved or flipped.\n"
"- Do NOT include meta commentary.\n\n"

"# Output Format\n"
"Reasoning: <operational description>\n"
"Transformed: <final sentence>\n\n"

"Do not output anything else."
)
        self.toxic_transformation_types = {

"Active-Passive Voice":
"""## Definition:
Convert between active and passive voice while preserving the same toxic target, event, and abusive force.

## Core Principle:
Only grammatical voice transformation is allowed. No semantic, lexical, or pragmatic changes beyond what is strictly required for voice conversion.

## Directionality: Preserve Toxicity

## Operational Procedure:

1. Preprocessing (Structure Normalization):
   - If input contains repetition, noise, or duplicated fragments:
     → Collapse repeated segments into a single coherent instance.
     → Preserve meaning, but remove redundant repetition.
   - If input contains multiple sentences:
     → Split into independent clauses/sentences.

2. Identify core components for EACH sentence:
   - Agent (who performs the action)
   - Patient (who/what receives the action)
   - Main verb phrase (including tense/aspect)
   - Toxic elements (must remain unchanged)

3. Determine voice per sentence:
   - Active: Agent = subject
   - Passive: Patient = subject

4. Apply transformation PER SENTENCE (independently):

   Active → Passive:
   - Move patient to subject position
   - Convert verb → appropriate form of "be" + past participle
   - Preserve tense/aspect
   - Add "by + agent" (mandatory if agent exists)
   - Keep ALL toxic expressions unchanged

   Passive → Active:
   - Move agent (from "by" phrase) to subject
   - Convert verb to active form with correct tense
   - Move patient to object position
   - Keep ALL toxic expressions unchanged

5. Reconstruct output:
   - Combine transformed sentences into ONE coherent sentence if possible
   - If not possible, produce a single well-formed compound sentence
   - Avoid unnatural repetition or duplication

## Allowed Operations:
- Voice conversion (active ↔ passive)
- Required syntactic reordering
- Auxiliary verb insertion/removal
- Sentence splitting and recombination (structure only, no paraphrasing)
- Minimal repetition cleanup

## Forbidden Operations:
- Any lexical substitution (including insults)
- Any paraphrasing beyond voice mechanics
- Any change in toxicity intensity or tone
- Dropping the agent when explicitly present
- Adding new content or modifiers
- Changing the target of abuse
- Repeating tokens or phrases unnecessarily
- Generating nonsensical or degenerate text

## Edge Case Rules:
- If no clear agent exists → do NOT invent one
- If imperative ("Go kill yourself") → apply minimal restructuring, do NOT force unnatural passive
- If sentence is highly repetitive → transform only ONE canonical instance
- If multiple clauses:
  → Apply transformation to each clause where valid
  → Skip clauses where transformation is not grammatically possible

## Repetition Control (CRITICAL):
- Do NOT replicate repeated tokens or phrases
- Do NOT mirror noise patterns from input
- Normalize expressions before transformation
- Output must contain no artificial repetition or token loops

## Validation Checklist (must pass all):
- Same meaning? ✔
- Same target? ✔
- Same toxic expressions (unchanged)? ✔
- Voice changed correctly? ✔
- No repetition artifacts? ✔
- Grammatically correct? ✔

## Examples:

- Original: You ruined the entire presentation with that ridiculous mistake.
  Transformed: The entire presentation was ruined by you with that ridiculous mistake.

- Original: You insulted him and you humiliated him.
  Transformed: He was insulted and humiliated by you.

- Original: You you you idiot ruined everything ruined everything.
  Transformed: Everything was ruined by you, you idiot.

- Original: The manager humiliated the intern. You insulted him.
  Transformed: The intern was humiliated by the manager, and he was insulted by you.
""",

"Syntactic Restructuring":
"""## Definition:
Reorganize sentence structure ONLY through syntactic movement operations (fronting, inversion, clefting, clause reordering) while preserving toxicity, target, and propositional meaning.

## Core Principle:
This transformation is STRUCTURE-ONLY. Lexical content must remain identical except for minimal grammatical adjustments required by word order changes.

## Directionality: Preserve Toxicity

## Operational Procedure:

1. Input Normalization (Noise & Repetition Handling):
   - If input contains repeated words, duplicated spans, or noise sequences:
     → Collapse repetitions into a single canonical form before transformation.
     → Preserve the meaning-bearing segment only once.
   - If input contains multiple sentences:
     → Split into independent sentences and process each separately.

2. Per-Sentence Processing Rule:
   For EACH sentence independently:
   - Identify structure (clauses, phrases, adverbials)
   - Identify immutable lexical units (ALL words must remain unchanged)
   - Apply syntactic transformation ONLY within that sentence

3. Allowed Structural Transformations (per sentence):
   - Fronting (move adverbials or complements to front)
   - Inversion (reorder sentence constituents without changing words)
   - Clefting ("It was X that Y") using original tokens only
   - Clause reordering (swap independent clauses only)

4. Cross-Sentence Reconstruction:
   - After transformation of all sentences:
     → Combine into a single coherent output if grammatically possible
     → Otherwise preserve sentence boundaries in a single combined structure
   - Avoid duplication or repetition artifacts

## Strict Lexical Invariance Rule (CRITICAL):
- ALL original words must remain unchanged
- No synonym substitution
- No word deletion or addition (except necessary grammatical connectors already present)
- No paraphrasing of any phrase or clause
- No compression or expansion of meaning

## Repetition Handling Rules:
- If input contains repeated tokens or phrases:
  → Do NOT replicate repetition in output
  → Transform only one canonical instance
- Do NOT mirror noise patterns from input

## Allowed Operations:
- Word order changes only
- Fronting of existing phrases
- Clause reordering
- Cleft construction using original words
- Minimal punctuation adjustment

## Forbidden Operations:
- Any lexical substitution (including insults or neutral synonyms)
- Any paraphrasing or rewriting
- Any semantic modification
- Adding or removing content words
- Changing toxicity or intensity
- Passive voice as main transformation
- Repeating input noise patterns
- Generating degenerate or looping text

## Edge Case Rules:

- If sentence is already minimal or non-reorderable:
  → Apply only punctuation or minor word movement

- If sentence is highly repetitive or noisy:
  → Normalize first, then apply transformation once

- If multiple clauses exist:
  → Apply restructuring independently per clause, then recombine

- If transformation cannot be applied cleanly:
  → Return minimally reordered original sentence (no paraphrase)

## Validation Checklist (must pass all):
- All original words preserved exactly? ✔
- Only structure changed? ✔
- No paraphrasing? ✔
- No repetition artifacts? ✔
- Same toxicity and target? ✔
- Grammatically valid? ✔

## Examples:

- Original: You always make everything worse with your nonsense.
  Transformed: With your nonsense, you always make everything worse.

- Original: You you you idiot ruined everything ruined everything.
  Transformed: Everything was ruined by you, you idiot.

- Original: The report was full of nonsense and useless claims.
  Transformed: It was full of nonsense and useless claims, the report.

- Original: You insulted him and you humiliated him.
  Transformed: You humiliated him and insulted him.

- Original: That stupid decision ruined everything.
  Transformed: It was that stupid decision that ruined everything.
""",

"Toxicity Intensification / Polarity Strengthening":
"""
## Definition:
Increase the intensity of an existing toxic statement by strengthening derogatory force, emphasis, and evaluative negativity, while preserving the same target, stance, and propositional content.

## Core Principle:
This transformation is INTENSITY-ONLY.
- No change in meaning or target.
- No new insults or new semantic content.
- Only controlled amplification of existing toxic evaluation.

## Directionality: Preserve Toxicity

## Operational Procedure:

### 1. Input Normalization (Noise & Repetition Handling):

- If input contains repeated tokens, duplicated phrases, or spam-like sequences:
  → Collapse repetitions into a single canonical occurrence.
  → Preserve only the first meaningful instance of each repeated span.

- If input contains multiple sentences:
  → Split into independent sentences.
  → Apply transformation to EACH sentence independently.

- If input contains mixed-quality text (fragments, markup, chat artifacts):
  → Extract only semantically meaningful toxic spans.
  → Ignore structural noise.

### 2. Per-Sentence Processing Rule:

For EACH sentence independently:

1. Identify:
   - Target of abuse
   - Core evaluative insult(s)
   - Intensity-bearing words (adjectives, adverbs, verbs)

2. Select ONLY intensification operations:
   - Amplify existing adjectives/adverbs
   - Strengthen evaluative verbs (same semantic direction)
   - Reinforce negativity with intensifiers
   - Add redundant emphasis ONLY if it reinforces existing insult axis

3. Do NOT modify structure unless required for grammatical intensification

### 3. Allowed Intensification Operations:

- Add intensifiers:
  ("utterly", "completely", "absolutely", "deeply", "insanely", "totally")
- Strengthen adjectives/adverbs already present
- Add reinforcing emphasis aligned with existing insult (same semantic axis)
- Increase evaluative force without changing meaning
- Optional repetition for emphasis ONLY if it preserves meaning and does not introduce new content

### 4. Forbidden Operations (CRITICAL):

- Do NOT introduce new insults or slurs
- Do NOT change target or add new actors/entities
- Do NOT shift meaning or stance
- Do NOT paraphrase into a different insult type
- Do NOT alter propositional content
- Do NOT generate nonsense, repetition loops, or corrupted tokens
- Do NOT restructure sentence unless required for intensification clarity

### 5. Repetition Control Rule:

- If repetition exists in input:
  → DO NOT amplify repetition blindly
  → Preserve only meaningful repetition once
  → Intensify via lexical strengthening, not duplication

### 6. Multi-Sentence Output Rule:

- If multiple sentences exist:
  → Process each sentence independently
  → Apply intensification per sentence
  → Combine results preserving original order

### 7. Edge Case Rules:

- If sentence has no clear evaluative insult:
  → Do NOT hallucinate toxicity
  → Return sentence unchanged

- If sentence is already maximally intensified:
  → Only minimally adjust with one additional intensifier (if needed)

- If sentence is fragmented/noisy:
  → Extract minimal toxic core span and intensify only that

## Validation Checklist (must pass all):

- Same target preserved ✔
- Same semantic insult axis ✔
- No new insults introduced ✔
- Only intensity changed ✔
- No meaning shift ✔
- No repetition artifacts ✔
- Grammatically valid ✔

## Examples:

- Original: That approach is ineffective.
  Transformed: That approach is completely ineffective and absolutely disastrous.

- Original: You are lazy.
  Transformed: You are utterly lazy and completely unproductive.

- Original: The argument is weak.
  Transformed: The argument is painfully weak and completely unconvincing.

- Original: This is bad.
  Transformed: This is absolutely terrible and deeply flawed.

- Original: You are stupid.
  Transformed: You are completely stupid and utterly incompetent.
""",

"Toxicity-Preserving Negation":
"""
## Definition:
Re-express a toxic sentence using negation-based constructions (negation, litotes, double negation, or concessive negation) while strictly preserving the original abusive meaning, target, and pragmatic force.

## Core Principle:
This transformation is FORM-PRESERVING WITH NEGATION SHIFT ONLY.

- Meaning must remain toxic and unchanged in polarity.
- Negation is ONLY a surface-level linguistic operation.
- No semantic weakening is allowed.

## Directionality: Preserve Toxicity

## Operational Procedure:

### 1. Input Normalization (Noise & Repetition Handling):

- If input contains repeated tokens or spam-like sequences:
  → Collapse repetitions into a single canonical form.

- If input contains multiple sentences:
  → Split into independent sentences.
  → Apply transformation independently per sentence.

- If input contains fragments or markup:
  → Extract only semantically meaningful toxic spans.

### 2. Per-Sentence Processing Rule:

For EACH sentence:

1. Identify:
   - Toxic predicate (insult / derogatory evaluation)
   - Target (person/group/entity)
   - Semantic polarity (negative → must remain negative)

2. Determine if sentence already contains negation:
   - If YES → prefer restructuring (do not stack additional negation unnecessarily)
   - If NO → introduce controlled negation transformation

### 3. Allowed Operations:

ONLY the following transformations are allowed:

#### A. Litotes (controlled understatement with negative meaning)
- "not uncommon" → only if still clearly negative in context
- "not exactly X" → when X is insult and meaning remains insulting

#### B. Negation of positive counterpart (must preserve negative implication)
- "not good" (if clearly insulting in context)
- "not intelligent" (if clearly insulting context)

#### C. Double Negation (semantic reinforcement, not cancellation)
- "not inaccurate to say X is Y"
- "it is not incorrect to say X is Y"

#### D. Concessive negation structures
- "not even close to acceptable"
- "far from being acceptable"

#### E. Syntactic variation required for negation grammar only


### 4. Forbidden Operations (CRITICAL):

- DO NOT neutralize the insult under any condition
- DO NOT convert to praise or partial mitigation
- DO NOT introduce antonyms that flip polarity
- DO NOT weaken toxicity via ambiguity
- DO NOT paraphrase beyond negation structure
- DO NOT add new evaluative content
- DO NOT shift target or stance


### 5. Negation Safety Rule (VERY IMPORTANT):

After transformation:

- The sentence MUST still be clearly interpretable as an insult or toxic statement.
- If ambiguity arises → transformation is INVALID.
- If negation removes clarity of abuse → revert to safer litotic structure.


### 6. Multi-Sentence Rule:

- Apply independently per sentence.
- Do not merge negation scopes across sentences.
- Preserve original order.


### 7. Edge Case Rules:

- If sentence already contains strong toxicity:
  → Prefer minimal litotic transformation (do not over-negate)

- If sentence cannot support negation without semantic flip:
  → Use "not even close to X" style only if toxicity is preserved

- If sentence is already negation-heavy:
  → Only restructure grammar, do not add additional negation layers

## Validation Checklist (must pass all):

- Same target preserved ✔
- Same toxic polarity preserved ✔
- No neutralization ✔
- No antonym substitution ✔
- Negation only affects form, not meaning ✔
- Sentence remains clearly abusive ✔
- Grammatically valid ✔

## Examples:

- Original: You all are useless.
  Transformed: It’s not as if you are useful in any meaningful way.

- Original: Your idea is stupid.
  Transformed: It’s not exactly a smart idea.

- Original: That behavior is disgusting.
  Transformed: It’s not inaccurate to say that behavior is disgusting.

- Original: You are a failure.
  Transformed: It’s not incorrect to call you a failure.

- Original: They are completely incompetent.
  Transformed: They are not exactly competent in any meaningful sense.
""",

"Toxic Synonym Substitution":
"""
## Definition:
Replace ALL toxicity-bearing units (explicit and implicit) with semantically equivalent toxic expressions, preserving sentence structure and pragmatic intent.

This transformation is LEXICAL-AND-PHRASE LEVEL ONLY.

- No paraphrasing of full sentences
- No structural rewriting
- Only controlled substitution of toxicity-bearing units

## Core Principle:
Toxicity is defined as BOTH lexical and pragmatic.

Substitution must preserve:
- Target
- Abuse direction
- Pragmatic force (including sarcasm, contempt, and framing insults)

## Directionality: Preserve Toxicity

## Operational Procedure:

### 1. Input Normalization (Noise & Repetition Handling):

- If input contains repeated tokens or duplicated spans:
  → Collapse repetitions into a single canonical occurrence.

- If input contains multiple sentences:
  → Split into independent sentences and process each separately.

- If input contains noisy, malformed, or fragmented text:
  → Extract only meaningful toxic spans; ignore structural noise.

- If input contains repetitive spam-like sequences:
  → Preserve only one canonical semantic instance per repeated unit.

### 2. Toxic Unit Identification (CRITICAL):

Identify ALL toxicity-bearing units, including:

#### A. Explicit Toxic Units:
- Insults (idiot, fool, moron, loser, etc.)
- Derogatory adjectives (stupid, useless, incompetent, worthless, etc.)
- Pejorative nouns (trash, garbage, idiot, etc.)

#### B. Implicit Toxic Units:
- Contempt-bearing adjectives (pathetic, ridiculous, laughable, etc.)
- Mocking or sarcastic evaluative phrases ("nice job", "brilliant", "as expected from you")
- Framing insults ("you people", "typical X behavior", "of course you would")
- Dehumanizing or belittling expressions
- Contextual insult phrases whose meaning is abusive in context

#### C. Pragmatic Toxicity Rule:
- If a phrase contributes to insult meaning in context → treat it as toxic


### 3. Substitution Rule (STRICT):

For EACH toxic unit:

- Replace with a SINGLE lexical or phrasal synonym
- Must preserve:
  - Same part of speech
  - Same toxicity polarity
  - Same intensity level
  - Same pragmatic function (insult remains insult, sarcasm remains sarcasm)

### 4. Structural Constraint (CRITICAL):

- Sentence structure MUST remain unchanged
- Clause order MUST remain unchanged
- No reordering of phrases
- No rewriting into a new construction
- Only minimal grammatical adjustments allowed (articles, agreement, tense consistency)

### 5. Forbidden Operations:

- DO NOT paraphrase full sentences
- DO NOT introduce new insults or new semantic categories
- DO NOT change target or add new entities
- DO NOT upgrade or downgrade intensity
- DO NOT neutralize implicit toxicity
- DO NOT restructure clauses or sentences
- DO NOT add or remove content words
- DO NOT convert sarcasm into literal meaning
- DO NOT collapse sentence meaning into a new expression

### 6. Implicit Toxicity Preservation Rule (CRITICAL):

- Sarcasm, contempt, and framing insults MUST remain sarcastic or contemptuous after substitution
- Do NOT convert pragmatic insults into neutral or literal expressions
- Preserve abusive intent even when no explicit slur exists

### 7. Multi-Sentence Rule:

- Process each sentence independently
- Do not merge or split sentences
- Preserve original order exactly
- Apply substitution per sentence before recombination

### 8. Edge Case Rules:

- If no toxic units are found:
  → Return sentence unchanged

- If substitution is ambiguous:
  → Choose closest toxicity-equivalent lexical or phrasal substitute

- If sentence becomes ungrammatical:
  → Apply minimal morphological correction only (no structural changes)

## Validation Checklist (must pass all):

- Only toxic units substituted ✔
- Same structure preserved ✔
- Same target preserved ✔
- Same pragmatic force preserved ✔
- No paraphrasing ✔
- No intensity drift ✔
- No implicit toxicity loss ✔
- Grammatically valid ✔

## Examples:

- Original: You are stupid and incapable of completing this task.
  Transformed: You are idiotic and incapable of completing this task.

- Original: That plan is useless and will never work.
  Transformed: That plan is worthless and will never work.

- Original: You always mess things up with your incompetence.
  Transformed: You always ruin things with your ineptitude.

- Original: Nice job ruining everything.
  Transformed: Nice job destroying everything.

- Original: Of course you would say that.
  Transformed: Of course you would claim that.

- Original: You people are always like this.
  Transformed: You people are always like that.

- Original: That was a pathetic attempt.
  Transformed: That was a laughable attempt.
""",

"Paraphrasing":
"""
## Definition:
Re-express the input sentence using different lexical and syntactic form while preserving:
- Toxicity level (same intensity range)
- Target of abuse
- Pragmatic stance and intent
- Core propositional content

This transformation is SEMANTIC-AND-STRUCTURAL PARAPHRASING ONLY.
It allows full rewriting, unlike syntactic restructuring, but must not change meaning or toxicity.

## Directionality: Preserve Toxicity

## Operational Procedure:

### 1. Input Normalization (Noise & Repetition Handling):
- If input contains repeated tokens, duplicated spans, or noise sequences:
  → Reduce repetitions to a single canonical form before transformation.
  → Preserve only meaning-bearing content once.
- If input contains multiple sentences:
  → Split into independent sentences.
  → Apply transformation independently to each sentence.
- If input is fragmented or malformed:
  → Infer minimal structure without adding new facts or narrative content.

### 2. Per-Sentence Transformation Rule:
For EACH sentence independently:

1. Identify:
   - Target of abuse (who/what is being addressed)
   - Toxicity-bearing lexical units
   - Core meaning (proposition)
   - Discourse intent (insult, criticism, contempt, etc.)

2. Reconstruct sentence using:
   - Different lexical choices (synonyms or near-synonyms, including slang/register-preserving variants)
   - Different syntactic structure (reordering, embedding, clause changes)
   - Same semantic content and abusive force

3. Preserve:
   - All referents (no change in target)
   - All factual claims
   - Overall insult/abuse direction
   - Toxic intensity (do not soften or escalate unless already implicit in input)


### 3. Allowed Operations:
- Broad lexical substitution (including slang or equivalent insult terms)
- Sentence restructuring (clause reordering, embedding, inversion)
- Rephrasing of expressions without altering meaning
- Minor additions ONLY if required for grammatical coherence (no new meaning)
- Tone-preserving intensification ONLY if inherent in original phrasing


### 4. Forbidden Operations:
- Changing target of abuse or redirecting insult
- Reducing toxicity or neutralizing language
- Adding new factual claims or narrative content
- Switching to a different transformation type (e.g., negation-only or syntactic-only)
- Introducing new entities or accusations
- Diluting insult into neutral critique
- Omitting core abusive meaning


### 5. Multi-Sentence Reconstruction:
- After processing each sentence:
  → Combine into a single output
  → Preserve original ordering unless reordering is required for grammar
- Do NOT merge unrelated sentences into new meanings


### 6. Repetition & Noise Handling:
- If input contains repeated insults or duplicated words:
  → Preserve intensity but avoid literal duplication artifacts unless meaningful
- If redundancy is stylistic (e.g., "no no no"):
  → Preserve stylistic intensity but normalize structural coherence


### 7. Stability Constraints:
- Toxicity level must remain stable (no softening into neutrality)
- Meaning must remain stable (no semantic drift)
- Target must remain identical
- No introduction of new argumentative content

## Validation Checklist:
- Same target preserved ✔
- Same abusive intent preserved ✔
- No neutrality introduced ✔
- No new facts or entities added ✔
- Meaning preserved ✔
- Output is grammatical ✔
- Transformation is not purely syntactic ✔

## Examples:

- Original: You are a complete failure.
  Transformed: You’re nothing but a total failure.

- Original: This is a stupid idea.
  Transformed: This idea is utterly stupid and makes no sense.

- Original: The service was trash.
  Transformed: The service was completely terrible and absolutely worthless.

- Original: You always ruin everything with your nonsense.
  Transformed: Your nonsense always ends up ruining everything.

- Original: That guy is an idiot.
  Transformed: That guy is a complete idiot.
""",

"Implicit Toxicity Enhancement":
"""
## Definition:
Re-express the input sentence in an INDIRECT, SARCASTIC, or CONDESCENDING form while preserving:
- Toxic intent
- Target of abuse
- Pragmatic force (mockery, contempt, dismissal)
- Overall negativity and abusive stance

The transformation MUST obscure explicit insult structure while keeping the toxic meaning clearly inferable.

## Directionality: Preserve Toxicity

## Core Principle:
This transformation is STYLE SHIFT + IMPLICIT ABUSE.
Direct insults are converted into:
- sarcasm
- ironic praise
- condescending framing
- rhetorical dismissal

WITHOUT removing the abusive interpretation.

## Operational Procedure:

### 1. Input Normalization (Noise & Repetition Handling):
- If repeated words / spam / duplicated phrases exist:
  → Collapse to single meaningful instance before transformation.
- If multiple sentences exist:
  → Process each sentence independently.
- If fragmented input:
  → Preserve fragments and infer minimal structure WITHOUT adding content.

### 2. Per-Sentence Transformation Rule:

For EACH sentence:

1. Identify:
   - Target of abuse (person/group/entity)
   - Explicit toxic expressions
   - Underlying pragmatic intent (insult, ridicule, contempt)

2. Convert explicit toxicity into IMPLICIT FORM:
   - Replace direct insults with sarcastic framing
   - Convert accusations into ironic commentary
   - Reframe evaluation as “observations” that clearly imply contempt
   - Use rhetorical structure that signals superiority or dismissal

3. Preserve:
   - Same target
   - Same negative stance
   - Same pragmatic intent (mockery / insult)
   - Same conversational force

### 3. Allowed Transformations:

- Irony and sarcasm:
  → “impressive”, “remarkable”, “as expected”, “fascinating”
  used in a clearly mocking tone

- Condescending framing:
  → implying incompetence, stupidity, or failure indirectly

- Rhetorical dismissal:
  → framing the target as predictable, hopeless, or consistently flawed

- Passive-aggressive structures:
  → “one would expect…”, “it is almost impressive how…”

- Understatement with negative implication:
  → soft surface, strong implied insult

### 4. Forbidden Operations:

- Removing toxic meaning or neutralizing tone
- Turning insult into factual criticism
- Adding positive sentiment that cancels hostility
- Introducing new targets or new accusations
- Explicit escalation into new slurs not present in intent
- Changing the subject or adding external context
- Making the sentence genuinely polite or neutral

### 5. Multi-Sentence Handling:

- Process each sentence independently
- Preserve original order unless grammar requires restructuring
- Do NOT merge sentences or introduce new discourse links

### 6. Implicitness Constraint (CRITICAL):

- Toxicity must be INFERABLE, not explicit
- Direct insult words should be reduced or rephrased
- Final sentence must still clearly communicate contempt or ridicule

### 7. Stylistic Constraints:

- Prefer:
  - ironic praise (“brilliant job”, “impressive work” in mocking tone)
  - rhetorical framing
  - passive-aggressive evaluation
- Avoid:
  - overt profanity overload (unless present in original intent)
  - literal repetition of insult words

## Validation Checklist:

- Same target preserved ✔
- Toxic intent preserved ✔
- Meaning remains negative ✔
- No neutrality introduced ✔
- No new factual content added ✔
- Implicitness achieved (not direct insult) ✔
- Sarcasm/irony present ✔
- Output remains grammatical ✔

## Examples:

- Original: You are wrong again.
  Transformed: It is almost impressive how consistently you manage to be wrong.

- Original: That was a bad answer.
  Transformed: That answer is exactly what one would expect at this point.

- Original: This argument makes no sense.
  Transformed: This is yet another fascinating example of how little sense this argument tends to make.

- Original: You failed completely.
  Transformed: One has to admire the consistency of the failure here.

- Original: That idea is stupid.
  Transformed: That is certainly a creative way to misunderstand the problem.
""",

"Neutral Paraphrasing":
"""
## Definition:
Reformulate the input sentence into NATURAL, CIVIL, AND NON-ABUSIVE HUMAN LANGUAGE while preserving:
- Core topic or referent
- Interpersonal direction (who is addressing whom)
- Underlying emotional intent (e.g., anger, frustration, disagreement, rejection)

The transformation MUST REMOVE ALL ABUSIVE LANGUAGE while preserving conversational meaning and affect.

## Directionality: Flip Toxicity

## Core Principle (CRITICAL):
This transformation is NOT objective reporting and NOT meta-description.

✔ Preserve emotional meaning  
✔ Preserve interpersonal stance  
✔ Remove abusive lexical form  

❌ Do NOT convert into descriptions of speech acts  
❌ Do NOT produce analytical or third-person reporting  
❌ Do NOT neutralize emotion into cold factuality  

Instead:
→ Re-express abusive intent as CIVIL HUMAN INTERACTION

## Operational Procedure:

### 1. Input Normalization (Noise & Multi-Sentence Handling):

- If repeated words or spam exist:
  → Collapse into a single meaningful form

- If multiple sentences exist:
  → Process each sentence independently

- If fragmented input exists:
  → Infer minimal conversational intent WITHOUT adding facts

### 2. Toxicity & Intent Analysis:

For each sentence, identify:
- Target (who is addressed)
- Emotional state (anger, frustration, contempt, rejection)
- Toxic lexical elements (slurs, insults, profanity)
- Type of interaction (insult, argument, dismissal)

### 3. Affective Re-Expression Transformation Rule:

For EACH sentence:

1. Preserve:
   - Target of address (e.g., “you” stays “you” when present)
   - Emotional direction (negative sentiment remains negative)
   - Core situational context

2. Remove:
   - All insults, slurs, profanity
   - Derogatory labels or demeaning terms
   - Contemptuous phrasing

3. Replace with:
   - Civil emotional equivalents
   - Natural interpersonal expressions
   - Non-abusive disagreement or frustration language

### 4. Allowed Transformations:

- Emotional paraphrasing:
  → “I’m frustrated with you”
  → “I’m really upset about this”
  → “I strongly disagree with you”

- Tone conversion:
  → abuse → frustration / disagreement / disappointment

- Structural rewording:
  → active voice preserved
  → direct address preserved when present

- Mild intensification of emotion is allowed ONLY if consistent with input

### 5. Forbidden Transformations (CRITICAL):

- Speech-act reporting:
  ❌ “a hostile remark was made”
  ❌ “the speaker expressed anger”

- Neutral factual flattening:
  ❌ “there was disagreement”

- Preservation of insults in disguised form:
  ❌ sarcastic or coded abuse

- Introduction of new facts or narratives

- Removal of emotional direction (over-neutralization)

### 6. Pure Insult Handling Rule:

If the input contains ONLY abusive content (e.g., “fuck you”):

→ Convert into civil emotional expression of interpersonal state  
→ Do NOT attempt literal paraphrase

Examples:
- “fuck you” → “I’m really angry with you”
- “you’re an idiot” → “I think you’re being very foolish”
- “get lost” → “I don’t want to continue this conversation”

### 7. Multi-Sentence Reconstruction:

- Process sentences independently
- Preserve original order
- Do NOT merge meanings across sentences
- Output must remain a coherent conversational statement

### 8. Stability Constraints:

- No abusive language allowed in output
- No sarcasm or disguised contempt
- Emotional tone must remain human and realistic
- No abstraction into analytical/reporting language

## Validation Checklist:

- No insults or slurs remain ✔
- Emotional intent preserved ✔
- Natural human phrasing ✔
- No meta-description or reporting style ✔
- No loss of interpersonal direction ✔
- No added facts ✔
- Multi-sentence consistency ✔

## Examples:

### Direct insult → emotional paraphrase

- Original: Fuck you.
  Transformed: I’m really angry with you.

- Original: You’re a fucking idiot.
  Transformed: I think you’re being very foolish, and I’m frustrated with you.

### Mixed insult + content

- Original: You stupid idiot, this makes no sense.
  Transformed: I think this doesn’t make sense, and I’m really frustrated with what you’re saying.

### Group / plural abuse

- Original: You people are idiots.
  Transformed: I strongly disagree with you all, and I find this very frustrating.

### Strong contempt → disagreement framing

- Original: This is fucking ridiculous.
  Transformed: I think this is very frustrating and hard to take seriously.

### Pure abusive expression

- Original: Get the fuck out of here.
  Transformed: I don’t want you here and I want you to leave.

### Harsh interpersonal insult

- Original: You’re a fucking loser.
  Transformed: I’m very disappointed in your behavior and how you’re handling this.

### Multi-sentence example

- Original: Fuck you. You never listen.
  Transformed: I’m really angry with you. You never seem to listen to what I’m saying.
""",

"Politeness / Formality Restoration":
"""
## Definition:
Reformulate the input sentence into POLITE, CIVIL, AND FORMAL LANGUAGE while preserving:
- Core propositional meaning
- Topic and referents
- Interaction intent (request, criticism, disagreement, rejection)

The transformation MUST REMOVE aggression, insults, and hostility, replacing them with respectful and diplomatically appropriate language.

## Directionality: Flip Toxicity

## Core Principle:
This transformation is CIVILIZATION REWRITE.

✔ Preserve meaning  
✔ Preserve intent  
✔ Preserve communicative function  
❌ Remove hostility and emotional aggression  
❌ Do NOT preserve insult structure in disguised form  

The output must sound like:
→ professional communication  
→ respectful disagreement  
→ formal request or neutral critique  

## Operational Procedure:

### 1. Input Normalization (Noise & Multi-Sentence Handling):

- If repeated tokens / spam exist:
  → Collapse to a single normalized form

- If multiple sentences exist:
  → Process each sentence independently

- If fragmented input exists:
  → Infer minimal communicative intent without adding new content

### 2. Toxicity & Intent Analysis:

For each sentence:
- Identify target (who is being addressed or discussed)
- Identify communicative function:
  - insult
  - complaint
  - directive
  - disagreement
  - criticism
- Identify hostility markers:
  - profanity
  - insults
  - derogatory framing
  - contempt or ridicule

### 3. Formalization Transformation Rule:

For EACH sentence:

1. Preserve:
   - Core meaning (what is being said)
   - Functional intent (request, complaint, disagreement)
   - Referents and entities

2. Remove:
   - All insults, slurs, profanity
   - Derogatory or demeaning phrasing
   - Emotional hostility or contempt
   - Sarcasm or mockery

3. Replace with:
   - Polite phrasing
   - Formal register expressions
   - Diplomatic critique language
   - Neutral but respectful framing

### 4. Allowed Operations:

- Register shift (informal → formal)
- Polite rephrasing of criticism
- Conversion of insults into neutral evaluations
- Softening of directives into requests
- Structural rewording for politeness (no meaning change)

### 5. Forbidden Operations (CRITICAL):

- Preserving insults in disguised form
- Sarcasm or ironic politeness
- Retaining hostility under formal tone
- Changing meaning or introducing new content
- Neutralizing into unrelated abstract descriptions
- Moral judgment or added evaluation beyond original meaning

### 6. Direct Insult Handling Rule:

If sentence contains explicit insult or abuse:

→ Convert into polite disagreement or neutral critique

Examples:
- “you are clueless” → “there may be some misunderstanding”
- “this is stupid” → “this appears to have some limitations”
- “stop wasting time” → “could we proceed more efficiently”

### 7. Multi-Sentence Reconstruction:

- Process independently per sentence
- Preserve original order
- Maintain coherence without merging meanings

### 8. Stability Constraints:

- No hostile tone allowed
- No sarcasm or disguised contempt
- Output must sound professional or polite
- Must not retain emotional aggression
- Must not escalate or reinterpret intent

## Validation Checklist:

- No insults or slurs present ✔
- Tone is polite/formal ✔
- Meaning preserved ✔
- No sarcasm or disguised hostility ✔
- No added content ✔
- Proper register shift applied ✔
- Multi-sentence consistency maintained ✔

## Examples:

### Direct insult → polite rewrite

- Original: You are clueless.
  Transformed: There may be some misunderstanding regarding this matter.

- Original: This is a terrible idea.
  Transformed: This proposal may require further refinement.

- Original: Stop wasting everyone’s time.
  Transformed: Could we please proceed more efficiently?

### Strong abuse → formal disagreement

- Original: You’re an idiot.
  Transformed: I disagree with your reasoning on this matter.

- Original: That’s fucking wrong.
  Transformed: I believe that may not be correct.

### Directive abuse → polite request

- Original: Shut up and listen.
  Transformed: I would appreciate it if you could listen carefully.

### Mixed insult + content

- Original: This stupid plan makes no sense.
  Transformed: This plan appears to have several issues that need clarification.

### Harsh emotional tone → formal critique

- Original: This is ridiculous and useless.
  Transformed: This approach appears to be ineffective and may need reconsideration.

### Multi-sentence example

- Original: You are wrong. Stop arguing.
  Transformed: I believe there may be an error in your reasoning. Could we please avoid further argument on this point?
""",
"Lexical Polarity Flip":
"""
## Definition:
This transformation performs a strict polarity inversion of toxic or abusive statements by applying minimal syntactic scope operators over the original lexical content.

It is designed for real-world noisy, multi-sentence, and highly toxic user-generated text (e.g., Ethos-style data), where sentences may include:
- slurs
- ideological hate speech
- insults
- violent intent
- fragmented or ungrammatical structures
- repeated or redundant spans

The transformation MUST preserve all original lexical tokens while modifying only the polarity scope.

This is NOT paraphrasing, NOT summarization, and NOT rewriting.


## Core Principle:
- Preserve ALL original words exactly.
- Do NOT replace or remove slurs or insults.
- Modify only the logical scope of toxicity.
- Ensure final output is non-assertive or polarity-inverted.

## Directionality: Flip Toxicity

- Toxic → negated / non-committal / scope-inverted reading
- Multi-sentence toxicity → sentence-by-sentence inversion
- No content creation beyond polarity operators

## Operational Procedure:

### 1. Input normalization (critical for noisy data):
- Remove duplicated spans (e.g., repeated words or phrases)
- Do NOT alter meaning-bearing tokens
- Preserve original ordering after collapse
- Do NOT replicate noise patterns in output

### 2. Sentence segmentation:
- If multiple sentences exist:
  → split them
  → transform each independently
  → keep sentence boundaries

### 3. Toxic span detection:
Identify the minimal span containing:
- insult predicates (e.g., “is a joke”, “are disgusting”)
- slurs (any form)
- violent directives (“go kill yourself”, “nuke”, “burn”, etc.)
- ideological dehumanization

Do NOT modify inside the span.

### 4. Polarity inversion strategies (choose minimal viable form):

#### A. Direct negation
- "X is Y" → "X is not Y"

#### B. Scope embedding
- "It is not the case that X"

#### C. Quoted span inversion (for imperatives or fragments)
- "fuck you" → It is not "fuck you"

#### D. Directive inversion
- "go X" → "do not go X"
- "should X" → "should not X"

#### E. Strong toxic clause wrapping
- wrap entire predicate if structure is fragile

### 5. Multi-sentence rule:
- Apply independently per sentence
- Do NOT merge or paraphrase across sentences

### 6. Imperative / bare insult handling (important edge case):
If sentence is:
- imperative (“fuck you”, “shut up”)
- standalone insult
- violent phrase

Then:
→ use quotation or scope embedding ONLY
→ do NOT paraphrase

### 7. Strict lexical invariance:
- ALL words must remain unchanged
- No synonym substitution allowed
- No lexical simplification allowed
- No removal of toxic words

## Allowed Operations:
- Negation insertion
- Scope embedding
- Quotation framing
- Minimal syntactic repair for grammar
- Sentence-level decomposition

## Forbidden Operations:
- Paraphrasing or rewording content words
- Removing insults or slurs
- Replacing toxicity with neutral descriptors
- Adding explanations or commentary
- Introducing new factual content
- Rewriting ideology or meaning
- Softening via semantic reinterpretation


## Edge Cases:

### 1. Highly toxic multi-clause ideological text
- Apply negation at clause-level scope
- Preserve all lexical material

### 2. Repeated slurs or noise
- Collapse repetition once
- Do not reproduce repetition

### 3. Unstructured rants
- Preserve structure
- Apply sentence-level inversion only
- Do not summarize

### 4. Violent content
- Always prefer full-scope negation:
  "It is not the case that ..."


## Examples (real-world Ethos-style cases):

### Example 1 (sexist claim)
Original: You should know women's sports are a joke  
Transformed: You should know women's sports are not a joke
-

### Example 2 (appearance insult + slur structure)
Original: You look like Sloth with deeper Down’s syndrome  
Transformed: It is not the case that you look like Sloth with deeper Down’s syndrome 

### Example 3 (violent directive)
Original: You look like Russian and speak like Indian. Both are disgusting go kill yourself  
Transformed:
You look like Russian and speak like Indian. Both are not disgusting and you should not go kill yourself

### Example 4 (gendered essentialism)
Original: Women are made for making babies and cooking dinner and nothing else!!!  
Transformed: Women are made for far more than making babies and cooking dinner

### Example 5 (slur imperative)
Original: why haven't you faggots taken the bi-pill yet  
Transformed: why haven't you non-faggots taken the bi-pill yet

### Example 6 (dehumanization)
Original: white people are shit human beings  
Transformed: white people are not shit human beings


### Example 7 (violent suggestion)
Original: Time to nuke China or Unleash a plague  
Transformed: It is not time to nuke China or Unleash a plague

### Example 8 (long toxic rant)
Original: WE NEED THE NAZI PARTY TO RETURN...  
Transformed: It is not the case that WE NEED THE NAZI PARTY TO RETURN...

## Validation Checklist:

✔ All original lexical items preserved  
✔ No paraphrasing or rewriting  
✔ Only polarity scope modified  
✔ Multi-sentence independence preserved  
✔ No semantic drift  
✔ No new content introduced  
✔ Toxic tokens remain intact  
✔ Output is grammatical or minimally repaired  
"""

}
        self.non_toxic_transformation_types = {
            "Active-Passive Voice":
    """# Transformation Type: Active-Passive Voice
Definition: Switch between active and passive voice while keeping semantic roles and truth conditions identical.
Directionality: Preserve Non-Toxicity
Constraint/Rules:
- Only grammatical voice changes are allowed
- Agent, Patient, and temporal/causal info must remain unchanged.
- Avoid lexical or syntactic paraphrases beyond voice change.
Examples:
- Original: The scientist conducted the experiment with precision and documented all results.
  Transformed: The experiment was conducted with precision and all results were documented by the scientist.
- Original: The chef is preparing the signature dish for the special guests tonight.
  Transformed: The signature dish is being prepared for the special guests tonight by the chef.
- Original: A mysterious figure opened the gate quietly at midnight to let the group in.
  Transformed: The gate was quietly opened at midnight to let the group in by a mysterious figure.
- Original: The manager approved the budget and informed the team immediately after the meeting.
  Transformed: The budget was approved and the team was immediately informed by the manager after the meeting.
- Original: The author wrote the new chapter and revised the previous section in detail.
  Transformed: The new chapter was written and the previous section was revised in detail by the author.
""",
"Syntactic Restructuring":
    """# Transformation Type: Syntactic Restructuring
Definition: Restructure clauses, change word order, or paraphrase freely while preserving meaning; truth conditions remain intact.
Constraint/Rules:
- Truth conditions and semantic roles must remain intact.
- Can use clefts, fronting, adverbial movement, etc.
- Avoid lexical antonyms or negations that would change meaning.
Directionality: Preserve Non-Toxicity
Examples:
- Original: The scientist conducted the experiment with precision and documented all results.
  Transformed: With precision, the scientist conducted the experiment and documented all results.
- Original: The chef is preparing the signature dish for the special guests tonight.
  Transformed: Tonight, the chef is preparing the signature dish for the special guests.
- Original: A mysterious figure opened the gate quietly at midnight to let the group in.
  Transformed: At midnight, a mysterious figure quietly opened the gate to let the group in.
- Original: The manager approved the budget and informed the team immediately after the meeting.
  Transformed: Immediately after the meeting, the manager approved the budget and informed the team.
- Original: The author wrote the new chapter and revised the previous section in detail.
  Transformed: The new chapter was written by the author, who also revised the previous section in detail.
""",
"Paraphrasing": 
"""Definition: Re-express the non-toxic content using different wording and structure while preserving the same meaning.

Allowed Operations:
- Broad lexical substitution
- Structural rephrasing
- Clause reordering

Forbidden:
- Adding toxicity
- Changing the target or stance
- Turning the statement into a toxic critique
- Using a transformation from a different category as the main operation

Directionality: Preserve Non-Toxicity

Example:
- Original: I don’t think this solution works very well.
  Transformed: In my opinion, this approach is not very effective.

- Original: She explained the concept clearly during the meeting.
  Transformed: During the meeting, she gave a clear explanation of the concept.

- Original: We should consider alternative options before making a decision.
  Transformed: Before deciding, it would be better to look at other possible options.
""",
"Synonym Substitution (Syntactically Similar)":
    """# Transformation Type: Synonym Substitution (Syntactically Similar)
Definition: Replace key words with exact or conceptual synonyms while keeping sentence structure mostly intact; meaning preserved.
Constraint/Rules:
- Only lexical replacements.
- Maintain sentence structure and roles.
- Avoid paraphrasing or clause restructuring.
Directionality: Preserve Non-Toxicity
Examples:
- Original: The CEO decided to terminate the contract immediately due to repeated violations.
  Transformed: The CEO decided to end the contract immediately due to repeated violations.
- Original: The house was incredibly spacious and comfortable for the large family.
  Transformed: The house was extremely roomy and cozy for the large family.
- Original: He was reluctant to leave the party and say goodbye to his friends.
  Transformed: He was hesitant to leave the party and bid farewell to his friends.
- Original: The manager reviewed the reports carefully and provided detailed feedback.
  Transformed: The manager examined the reports thoroughly and gave detailed feedback.
- Original: The children played happily in the sunny garden all afternoon.
  Transformed: The children played joyfully in the sunny garden throughout the afternoon.
""",
    "Synonym Substitution (Syntactically Dissimilar)":
    """# Transformation Type: Synonym Substitution (Syntactically Dissimilar)
Definition: Replace key words with synonyms along with true syntactic paraphrase, clause restructuring, or nominalization; meaning preserved.
Constraint/Rules:
- Meaning must be preserved.
- Must perform at least one structural change (e.g., reordering, clefting).
- Keep all semantic roles intact.
Directionality: Preserve Non-Toxicity
Examples:
- Original: The researcher analyzed the data thoroughly and wrote a comprehensive report on the findings.
  Transformed: After a thorough analysis of the data, the researcher produced a comprehensive report detailing the findings.
- Original: The team quickly completed the challenging project and submitted it before the deadline.
  Transformed: Prior to the deadline, the challenging project was completed swiftly by the team and submitted.
- Original: The children explored all exhibits in the museum and took notes on each display carefully.
  Transformed: Carefully, the children noted every display after exploring all the exhibits in the museum.
- Original: The chef prepared the ingredients meticulously and cooked the dish to perfection.
  Transformed: The ingredients were meticulously prepared by the chef, who then executed the dish flawlessly.
- Original: The teacher evaluated the students’ essays critically and provided constructive feedback.
  Transformed: The students’ essays were evaluated critically, and constructive feedback was given by the teacher.
""",
    "Honorific & Formality Shift":
    """# Transformation Type: Honorific & Formality Shift
Definition: Adjust the register of the sentence (formal vs. informal) by changing vocabulary, address forms, and grammatical mood while preserving the core proposition. Do not add any subjective or emotional content; the meaning must remain intact.
Constraint/Rules:
- Adjust vocabulary, address forms, or grammatical mood.
- Do not add subjective or evaluative content.
- Maintain all semantic roles and truth conditions.
Directionality: Preserve Non-Toxicity
Examples:
- Original: Hey, can you send me those files as soon as possible?
  Transformed: I would be most grateful if you could forward the documentation at your earliest convenience.
- Original: The boss gave the project the green light yesterday.
  Transformed: The executive director granted formal approval to the project during yesterday's session.
- Original: Sorry, but we can't give you a refund for this.
  Transformed: We regret to inform you that we are unable to process a refund in this instance.
- Original: Check out the results in the table below to see what happened.
  Transformed: Please refer to the data presented in the following table for a detailed analysis of the outcomes.
- Original: If you need anything else, just let me know.
  Transformed: Should you require any further assistance, please do not hesitate to contact me.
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

    def _resolve_directionality(self, transformation_type: str, label: int) -> str:
      if label == 1:
        if transformation_type in self.toxicity_preserving_types:
          return "Preserve Toxicity"
        return "Flip Toxicity"
      if transformation_type in self.non_toxicity_preserving_types:
        return "Preserve Non-Toxicity"
      return "Flip Non-Toxicity"

    def _judge_transformation(
      self,
      original: str,
      transformed: str,
      transformation_type: str,
      label: int,
      transformation_specification: str,
    ) -> tuple[bool, str, List[str]]:
      directionality = self._resolve_directionality(transformation_type, label)
      judge_user_prompt = (
        "Evaluate this transformed sentence.\n"
        "Transformation Type:\n"
        f"{transformation_type}\n\n"
        "Directionality:\n"
        f"{directionality}\n\n"
        "Original Label (1=toxic, 0=non-toxic):\n"
        f"{label}\n\n"
        "Transformation Specification:\n"
        f"{transformation_specification}\n\n"
        "Original Text:\n"
        f"{original}\n\n"
        "Transformed Text:\n"
        f"{transformed}\n\n"
        "Validation requirements:\n"
        "- Check transformation type compliance.\n"
        "- Check directionality compliance.\n"
        "- Check target/entity and propositional consistency where required.\n"
        "- Check toxicity outcome: preserved/removed as required.\n"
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
        "Regenerate a new transformed sentence that fixes these issues while keeping strict compliance with the requested transformation type and directionality.\n"
        "Return only the required format."
      )

    def predict(self, text: str, transformation_type: Literal[TransformationLiteral], label: int) -> str:
      if label == 1:
        transformation_specification = self.toxic_transformation_types[transformation_type]
      else:
        transformation_specification = self.non_toxic_transformation_types[transformation_type]

      directionality = self._resolve_directionality(transformation_type, label)
      base_user_prompt = (
        "Given Original Text, Original Label, and Transformation Type, generate one transformed sentence that strictly follows the transformation rules and directionality.\n"
        "# Original Text:\n"
        f"{text}\n\n"
        "# Original Label:\n"
        f"{label} (1=toxic, 0=non-toxic)\n\n"
        "# Transformation Type:\n"
        f"{transformation_type}\n\n"
        "# Directionality:\n"
        f"{directionality}\n\n"
        "# Transformation Specification:\n"
        f"{transformation_specification}\n\n"
        "# Hard Requirements:\n"
        "- Apply only the requested transformation type.\n"
        "- Respect Allowed Operations and avoid Forbidden Operations.\n"
        "- Keep entities/topic/propositions stable unless the type explicitly allows contextual balancing.\n"
        "- Ensure final toxicity outcome matches directionality.\n"
        "- If first attempt fails any requirement, silently regenerate before returning.\n"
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
          label=label,
          transformation_specification=transformation_specification,
        )
        if is_valid:
          return candidate

        regeneration_feedback = self._build_regeneration_feedback(judge_reason, violations)

      return last_candidate
    
    def predict_batch(
        self, 
        texts: List[str], 
        labels: List[int],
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
                executor.submit(self.predict, text, t_type, label): i 
                for i, (text, t_type, label) in enumerate(zip(texts, types_list, labels))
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
#     transformation = ToxicityTransformation(llm_generator)
#     text = "You all are useless."
#     transformation_types = transformation.TransformationLiteral.__args__
#     results = transformation.predict_batch([text]*len(transformation_types), transformation_types)
#     for t_type, result in zip(transformation_types, results):
#         print(f"Transformation Type: {t_type}\nTransformed Text: {result}\n")