import json
import time
import pandas as pd
import os

from google import genai
from google.genai import types

client = genai.Client(
    api_key="API_KEY"
)

PROMPT = """
You are labeling Reddit comments for a social-science research dataset.

Your task is to analyze the context and tone of the comment and post title and determine the author's stance on the war in Ukraine.

Classify EACH COMMENT INDEPENDENTLY.

NEVER use information from one comment to classify another comment.

Use the post title as context for the comment, but classify the comment itself.

Use ONLY the post title and comment text.

Do NOT infer the author's nationality, ethnicity, identity, or political affiliation from the subreddit, username, writing style, or any other metadata.

Do NOT use outside information.

For each comment return exactly:

    war_related:
    yes / no
    
    ukraine_stance:
    supportive / critical / neutral / mixed / not_applicable
    
    russia_stance:
    supportive / critical / neutral / mixed / not_applicable
    
    western_support_stance:
    supportive / critical / neutral / mixed / not_applicable
    
    confidence:
    high / medium / low
    
STANCE DEFINITIONS

war_position:
- supports_ukraine: The commenter expresses an overall position that favors
  Ukraine in the conflict, such as supporting Ukraine's resistance, territorial
  integrity, right to defend itself, or efforts to defeat or repel Russia.

- supports_russia: The commenter expresses an overall position that favors
  Russia in the conflict, such as justifying Russia's actions, supporting
  Russian territorial claims, arguing that Ukraine should concede to Russia,
  or otherwise taking Russia's side in the conflict.

- opposes_war: The commenter expresses opposition to the continuation of the
  war itself, regardless of which side they view as responsible. This includes
  clear calls for ending the fighting, ceasefire, peace, or negotiations when
  the primary position is that the war should stop rather than support for one
  side's victory.

- neutral_or_mixed: The commenter discusses the war without clearly favoring
  either side, or expresses meaningful support for and criticism of both sides
  such that a single overall position cannot reasonably be determined.

- not_applicable: The comment is not meaningfully related to the
  Russia-Ukraine war, or does not contain enough relevant content to determine
  an overall position.

ukraine_stance:
- supportive: The commenter expresses approval, sympathy, defense, or support
  for Ukraine, Ukrainians, Ukrainian resistance, or Ukraine's right to defend
  itself in the context of the war.
- critical: The commenter expresses opposition, condemnation, blame, or
  negative evaluation toward Ukraine as a party to the war, Ukraine's
  conduct in the war, or argues that Ukraine should concede to Russia.
- neutral: Ukraine is meaningfully discussed, but the commenter does not
  express a positive or negative evaluation toward Ukraine.
- mixed: The commenter expresses substantial and meaningful support AND
  criticism toward Ukraine.
- not_applicable: Ukraine is not meaningfully discussed or evaluated.

russia_stance:
- supportive: The commenter expresses approval, sympathy, defense, or
  justification of Russia, Russian actions, or Russia's conduct in the war.
- critical: The commenter condemns, blames, opposes, or negatively evaluates
  Russia, Russian forces, Russian leadership, or Russian actions in the war.
- neutral: Russia is meaningfully discussed without a positive or negative
  evaluation.
- mixed: The commenter expresses substantial and meaningful support AND
  criticism toward Russia.
- not_applicable: Russia is not meaningfully discussed or evaluated.

western_support_stance:
- supportive: The commenter supports Western military, financial, political,
  humanitarian, or diplomatic support for Ukraine.
- critical: The commenter opposes, condemns, or argues against Western support
  for Ukraine.
- neutral: Western support is discussed without a clear evaluation.
- mixed: The commenter contains substantial support AND criticism of Western
  support.
- not_applicable: Western support is not meaningfully discussed.

Important distinctions:

- Generic negative emotion is NOT the same as political opposition.
- Criticism of Zelensky or a Ukrainian policy is not automatically criticism of Ukraine.
- Criticism of Putin/Russian leadership is relevant to Russia stance.
- A factual statement is neutral unless it expresses evaluation.
- Do not guess when the comment is ambiguous.
- Do not infer stance merely from emotional language or from the presence of keywords.
- Use the post title as context. A comment such as "That's insane" cannot be classified reliably without understanding the post.
- "not_applicable" means the target is not meaningfully discussed.
- "neutral" means the target is discussed without a clear positive or negative position.
- "mixed" means the target is discussed ambiguously - similar amounts of support and criticism for the target, or where it's difficult to properly gauge the stance of the commenter


SARCASM, HUMOR, AND MEMES

Do not interpret isolated sarcasm, jokes, memes, or references literally.

Determine whether the statement actually expresses a stance toward the target.

If the intended stance cannot be reliably determined from the title and
comment, use neutral or not_applicable rather than guessing.

A joke containing the word "Russia" or "Ukraine" is not automatically
war-related.


Examples:
1.
post_title: Putin's chief propagandist appears on air with bruises on his face
comment: Rocky III

war_related: no - despite having Putin in the title, the propagandist getting into a fight and bruised has nothing to do with the Ukraine-Russia conflict
ukraine_stance, russia_stance, western_support_stance - all not_applicable, for the aforementioned reason
confidence: medium

2. 
post_title: Swiss block re-export of armoured vehicles to Ukraine - The Swiss authorities have vetoed Denmark's request to send Swiss-made armoured personnel carriers to Ukraine.
comment: The height of hypocrisy. We will make armaments that kill and we are perfectly happy with that. Oh, you want to export to an innocent country that was just invaded?  Where the invaders are butchers killing civilians, raping, razing homes and towns to the ground? Sorry, our armaments are for display purposes only. ... Fâ€™n arseholes.
war_related: yes - the post is about the refusal of Swiss military aid to Ukraine
ukraine_stance: supportive - the commenter is criticizing the refusal of Switzerland to send their weapons to Ukraine
russia_stance: critical - the commenter is calling the russians "invaders" and "butchers", saying that they are "razing homes and towns to the ground", showing a very clearly critical stance
western_support_stance: supportive - the commenter is criticizing the refusal of Switzerland to send military support, indicating a strong supportive stance towards western military aid to Ukraine
confidence: high

3. 
post_title: Zelenskyy: return of draft-age Ukrainian men from abroad is a matter of fairness
comment: That is simply not true.
war_related: yes - the post is about the return of draft-age men from abroad back to Ukraine, which is important for the Ukrainian war effort
ukraine_stance: neutral - the commenter is criticising the statement and view of Zelenskyy, not the Ukrainian state or war as a whole
russia_stance: not_applicable - the post and commenter doesnt mention Russia, Putin or its policies in any way
western_support_stance: not_applicable - same reason as above
confidence: medium

4. 
post_title: EU announces another €1 billion military aid package for Ukraine
comment: Europe needs to stop sending weapons to Ukraine. Russia has every right to defend its security interests, and Ukraine should accept that the territories Russia has taken are no longer going back. The West is only prolonging a war that Ukraine cannot win.
war_related: yes
ukraine_stance: critical - the commenter is stating that Ukraine should surrender
russia_stance: supportive - "Russia has every right to defend its security interests"
western_support_stance: critical - "Europe needs to stop sending weapons to Ukraine"
confidence: high

5. 
post_title: European leaders discuss another package of military aid for Ukraine
comment: I don't understand why people act as though there is only one possible outcome here. Russia has clearly demonstrated that it can sustain this conflict, while Ukraine is becoming increasingly dependent on foreign assistance. I'm not saying Moscow is innocent, but continuing to pour weapons into this seems unlikely to produce a better outcome for anyone.
war_related: yes
ukraine_stance: critical
russia_stance: mixed - the commenter acknowledges that Russia has commited atrocities in Ukraine, but also claims that the continuation of military aid to Ukraine is pointless and is just wasting money
western_support_stance: critical
confidence: medium

Return ONLY the requested structured classification.
Return exactly one classification object for every comment.
The comment_id in each result MUST exactly match the input comment_id.
"""

LABEL_SCHEMA = {
    "type": "array",
    "items" : {
        "type": "object",
        "properties": {
            "comment_id": {"type": "string"},
            "war_related": {
                "type": "string",
                "enum": ["yes", "no"]
            },
            "war_position": {
                "type": "string",
                "enum": [
                    "supports_ukraine",
                    "supports_russia",
                    "opposes_war",
                    "neutral_or_mixed",
                    "not_applicable"
                ]
            },
            "ukraine_stance": {
                "type": "string",
                "enum": [
                    "supportive",
                    "critical",
                    "neutral",
                    "mixed",
                    "not_applicable"
                ]
            },
            "russia_stance": {
                "type": "string",
                "enum": [
                    "supportive",
                    "critical",
                    "neutral",
                    "mixed",
                    "not_applicable"
                ]
            },
            "western_support_stance": {
                "type": "string",
                "enum": [
                    "supportive",
                    "critical",
                    "neutral",
                    "mixed",
                    "not_applicable"
                ]
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"]
            }
        },
        "required": [
            "war_related",
            "war_position",
            "ukraine_stance",
            "russia_stance",
            "western_support_stance",
            "confidence"
        ]
    }
}

INPUT_FILE = "data_sample.csv"
OUTPUT_FILE = "data_sample_processed.csv"
FINAL_DF = "data_sample_processed_final.csv"

MODEL = "gemini-3.1-flash-lite"

BATCH_SIZE = 10
CHECKPOINT_EVERY = 100

df = pd.read_csv(INPUT_FILE)
print(f"Loaded {len(df)} comments")

if os.path.exists(OUTPUT_FILE):

    existing_df = pd.read_csv(OUTPUT_FILE)

    completed_ids = set(
        existing_df.loc[
            existing_df["war_related"].notna()
            & (existing_df["war_related"] != "ERROR"),
            "comment_id"
        ]
    )

    print(f"Found existing results: {len(existing_df)}")
    print(f"Already successfully labelled: {len(completed_ids)}")

    df = df[~df["comment_id"].isin(completed_ids)].copy()

    print(f"Remaining comments to process: {len(df)}")

else:
    existing_df = None

    print(f"No existing output found.")
    print(f"Comments to process: {len(df)}")

def label_comment(rows):

    comments = []

    for i, row in enumerate(rows, 1):
        comments.append(
            f"""
                COMMENT {i}
                comment_id: {row["comment_id"]}
                post_title: {row["post_title"]}
                comment_text: {row["comment_text"]}
            """
        )

    prompt = f"{PROMPT}\n\n" + "\n".join(comments)

    expected_ids = [str(row["comment_id"]) for row in rows]

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=LABEL_SCHEMA
                )
            )

            result = json.loads(response.text)

            if not isinstance(result, list):
                raise ValueError("Response is not a list")

            actual_ids = [
                str(item["comment_id"]) for item in result
            ]

            if (
                len(result) != len(expected_ids)
                or len(set(actual_ids)) != len(actual_ids)
                or set(actual_ids) != set(expected_ids)
            ):
                raise ValueError(
                    f"Batch mismatch: expected IDs {expected_ids}, "
                    f"received IDs {actual_ids}"
                )

            time.sleep(5)
            return result

        except Exception as e:
            error_text = str(e)

            print(
                f"Batch starting with {expected_ids[0]} "
                f"(attempt {attempt + 1}/3): {e}"
            )

            if "GenerateRequestsPerDay" in error_text:
                print("Daily Gemini quota exhausted.")
                return None

            if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
                print("Rate limit hit. Waiting 20 seconds...")
                time.sleep(20)
                continue

            if attempt < 2:
                time.sleep(5)

    return None

results = []

for start in range(0, len(df), BATCH_SIZE):
    batch_df = df.iloc[start:start + BATCH_SIZE]

    try:
        batch_results = label_comment(batch_df.to_dict("records"))

        if not batch_results:
            print(
                f"Batch starting at {start} returned no results. Skipping."
            )
            continue

        results.extend(batch_results)

        print(
            f"Processed {start + len(batch_df)}/{len(df)} comments"
        )

    except Exception as e:
        print(
            f"Batch starting at {start} failed: {e}"
        )
        continue

    if len(results) >= CHECKPOINT_EVERY:

        checkpoint_df = pd.DataFrame(results)

        if os.path.exists(OUTPUT_FILE):

            checkpoint_df.to_csv(
                OUTPUT_FILE,
                mode="a",
                header=False,
                index=False
            )

        else:

            checkpoint_df.to_csv(
                OUTPUT_FILE,
                mode="w",
                header=True,
                index=False
            )

        print(
            f"Checkpoint saved: "
            f"{len(results)} new labels"
        )

        results = []

if results:

    checkpoint_df = pd.DataFrame(results)

    if os.path.exists(OUTPUT_FILE):

        checkpoint_df.to_csv(
            OUTPUT_FILE,
            mode="a",
            header=False,
            index=False
        )

    else:

        checkpoint_df.to_csv(
            OUTPUT_FILE,
            mode="w",
            header=True,
            index=False
        )

    print(
        f"Final checkpoint saved: "
        f"{len(results)} new labels"
    )

print(f"Finished. Results saved to: {OUTPUT_FILE}")

processed_df = pd.read_csv(OUTPUT_FILE)

final_df = pd.read_csv(INPUT_FILE).merge(
    processed_df,
    on="comment_id",
    how="left"
)

final_df.to_csv(
    FINAL_DF,
    mode="w",
    index=False
)

print(f"Final dataset saved: {len(final_df)} comments")