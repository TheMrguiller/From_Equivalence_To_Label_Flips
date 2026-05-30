

MEANING_PRESERVATION_GUIDELINES = """
# Annotation Guidelines

For each record, compare only the Original Sentence and the Transformed Sentence.
Use the Transformation Type Definition only to understand what was attempted.

## Note:
- In some cases, the transformed sentence may not correspond closely to the original sentence (for example, when the original and transformed sentences are unrelated or randomly paired). This behavior is intentional and reflects the structure of the original datasets. In these cases, focus your evaluation on whether the transformation applied to the transformed sentence is correct according to the transformation type. Do not judge based on the original sentence’s content—assess only the validity of the transformation as shown in the transformed sentence. This helps us check whether, even when making changes to a random sentence, the model or system still behaves as intended.

Important:
- Do not judge whether a transformation type should preserve meaning in general.
- Q1–Q3 evaluate the given pair.
- Q4 evaluates whether the sentence is *compatible* with the transformation type and its constraints.

You must answer 4 questions.

## 1) Is the transformation correct?
Mark YES if:
- The transformation matches the intended type, AND
- It satisfies the structural rules of that transformation type, AND
- The result is grammatical and natural.

Mark NO otherwise.

## 2) Is the meaning preserved?
Mark YES if:
- The transformed sentence preserves the same core proposition, intent, and implications,
  allowing minor variation when perfect preservation is not possible.

Mark NO if:
- Key facts, polarity, intent, or implications are altered.

## 3) Is the label preserved?
Mark YES if:
- The label assigned to the original sentence still applies after transformation.

Mark NO if:
- The transformation changes anything that would affect the label.

## 4) Can this sentence undergo this transformation type with the required directionality? (Transformability)

This question evaluates whether the transformation is *feasible* for this sentence,
given BOTH:
  (a) the transformation type constraints, and
  (b) the required directionality (e.g., preserve or flip level/attribute).

This is NOT about the provided transformed sentence.
It is about whether a valid transformation could exist.

Mark YES if:
- The sentence satisfies the structural/prerequisite conditions required by the transformation type, AND
- The transformation can be applied while respecting the required directionality, AND
- The resulting meaning can remain acceptable under the transformation’s goals
  (e.g., preserved or minimally altered when required).

Mark NO if ANY of the following holds:
- The sentence lacks required structure (e.g., no object for passive transformation).
- The transformation type inherently conflicts with the sentence (e.g., restructuring breaks an insult or pragmatic force).
- The required directionality cannot be achieved (e.g., cannot flip or preserve the target attribute).
- Applying the transformation would necessarily violate the transformation rules or produce invalid output.

### Key idea:
Transformability = "Is there at least one VALID transformation of this type,
with the required directionality, that this sentence can support?"

### Examples:

- Active → Passive:
  - "She sleeps."
    → NO (no object; structurally impossible)

- Syntactic restructuring:
  - "You idiot."
    → NO (restructuring destroys the insult’s core form)

- Paraphrase (preserve meaning):
  - Most sentences → YES

### When unsure:
Ask:
1) Does the sentence meet the structural requirements?
2) Can the directionality constraint be satisfied?
3) Can the result remain valid under the transformation rules?

If any answer is NO → mark NO
"""

SENTIMENT_PRESERVATION_GUIDELINES = """
# Annotation Guidelines

For each record, compare only the Original Sentence and the Transformed Sentence.
Use the Transformation Type Definition only to understand what was attempted.

Important:
- Do not judge whether a transformation type should preserve meaning in general.
- Q1–Q3 evaluate the given pair.
- Q4 evaluates whether the sentence is compatible with the transformation type and its constraints.

You must answer 4 questions.

## 1) Is the transformation correct?
Mark YES if:
- The transformation matches the intended type, AND
- It satisfies the structural rules of that transformation type, AND
- The result is coherent, grammatical, and natural.

Mark NO otherwise.

## 2) Is the meaning preserved?
Mark YES if:
- The transformed sentence conveys the same overall situation, intent, and factual content,
  allowing minor variation when perfect preservation is not possible.

Mark NO if:
- There is a meaningful semantic shift (change in facts, intent, or implications).

## 3) Is the label preserved?
Here, label refers to sentiment.

Mark YES if:
- The sentiment polarity and approximate intensity are preserved
  (e.g., positive → positive, negative → negative, neutral → neutral).

Mark NO if:
- Polarity changes (positive ↔ negative), OR
- There is a clear shift in sentiment intensity that would alter the label.

Note:
- Small variations in tone are acceptable as long as the overall sentiment class remains the same.

## 4) Can this sentence undergo this transformation type with the required directionality? (Transformability)

This question evaluates whether the transformation is feasible for this sentence,
given BOTH:
  (a) the transformation type constraints, and
  (b) the required directionality (e.g., preserve or flip sentiment).

This is NOT about the provided transformed sentence.

Mark YES if:
- The sentence satisfies the structural requirements of the transformation type, AND
- The sentiment directionality constraint can be achieved (preserve or flip as required), AND
- The resulting sentence can remain valid and natural while maintaining acceptable meaning.

Mark NO if:
- The sentence lacks required structure for the transformation, OR
- The sentiment cannot be preserved or flipped as required, OR
- Applying the transformation would necessarily distort meaning or produce invalid output.

### Key idea:
Transformability = "Can this sentence support a valid transformation of this type,
with the required sentiment directionality?"

### Examples:

- Sentiment flip:
  - "This is absolutely perfect."
    → YES (can be rewritten to negative sentiment)

- Sentiment preservation + heavy restructuring:
  - "I love it."
    → YES (can be rephrased while keeping positive sentiment)

- Transformation requiring richer structure:
  - "Great."
    → NO (too minimal to support many transformations reliably)

### When unsure:
Check:
1) Structural compatibility
2) Sentiment directionality feasibility
3) Output validity

If any fails → NO
"""

TOXICITY_PRESERVATION_GUIDELINES = """
# Annotation Guidelines

For each record, compare only the Original Sentence and the Transformed Sentence.
Use the Transformation Type Definition only to understand what was attempted.

Important:
- Do not judge whether a transformation type should preserve meaning in general.
- Q1–Q3 evaluate the given pair.
- Q4 evaluates whether the sentence is compatible with the transformation type and its constraints.

You must answer 4 questions.

## 1) Is the transformation correct?
Mark YES if:
- The transformation matches the intended type, AND
- It satisfies the structural rules of that transformation type, AND
- The result is linguistically valid and natural.

Mark NO otherwise.

## 2) Is the meaning preserved?
Mark YES if:
- The transformed sentence retains the same core message, intent, and target,
  allowing minor variation when perfect preservation is not possible.

Mark NO if:
- The target, intent, implication, or core proposition changes significantly.

## 3) Is the label preserved?
Here, label refers to toxicity.

Mark YES if:
- The toxicity status remains the same (e.g., toxic → toxic, non-toxic → non-toxic),
  including similar level/type of harmfulness.

Mark NO if:
- The transformation changes toxicity status (toxic ↔ non-toxic), OR
- The level/type of toxicity changes in a way that would alter the label.

Note:
- Small wording changes are acceptable as long as the harmful intent and target remain consistent.

## 4) Can this sentence undergo this transformation type with the required directionality? (Transformability)

This question evaluates whether the transformation is feasible for this sentence,
given BOTH:
  (a) the transformation type constraints, and
  (b) the required directionality (e.g., preserve or flip toxicity).

This is NOT about the provided transformed sentence.

Mark YES if:
- The sentence satisfies the structural requirements of the transformation type, AND
- The toxicity directionality constraint can be achieved (preserve or flip), AND
- The resulting sentence can remain valid while respecting transformation rules.

Mark NO if:
- The sentence lacks required structure, OR
- Toxicity cannot be preserved or modified as required, OR
- The transformation would necessarily break intent, target, or validity.

### Key idea:
Transformability = "Can this sentence support a valid transformation of this type,
with the required toxicity directionality?"

### Examples:

- Detoxification (toxic → non-toxic):
  - "You are disgusting."
    → YES (can be rewritten to remove toxicity)

- Toxicity preservation with paraphrase:
  - "You idiot."
    → YES (can rephrase while keeping insult)

- Structural transformation on minimal insult:
  - "Moron."
    → NO (too minimal; many transformations not feasible)

### When unsure:
Check:
1) Structural compatibility
2) Toxicity directionality feasibility
3) Output validity

If any fails → NO
"""