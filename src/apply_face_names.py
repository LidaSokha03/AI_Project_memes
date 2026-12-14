"""
Put the names of recognized public figures into the VLM viewpoints.

Prompt v2 does not let the VLM name people by their face, so many viewpoints have a
generic target ("чоловік в костюмі", "старший чоловік": a man in a suit, an older man), which the clustering drops.
recognize_faces.py found who is actually in the picture. Here, in every meme, the generic
person targets are replaced by the recognized names:
  - generic viewpoints (in their original order) are paired with recognized figures
    (largest face first); each figure is used once;
  - the gender must fit: "жінка ..." (a woman ...) only takes a woman, "чоловік ..."
    (a man ...) only a man; neutral words ("людина" person, "персонаж" character) take
    anyone; group words ("люди" people, "чоловіки" men) are never replaced, since they mean several people;
  - generic targets left without a figure stay generic; targets the VLM already named
    are not touched.
Then role targets ("російський лідер" Russian leader, "президент" president, "політик"
politician) get a name too, but only when exactly one figure is still free and it fits the
nationality in the target: "російський ..." takes a Russian figure, "український ..." a
Ukrainian one, another nationality ("іранський" Iranian) a foreign one. With two or more
candidates the role target stays as it is, since the wrong person would be worse.
A replaced viewpoint keeps its aspect, opinion and sentiment: only the target changes.

Output: data/processed/07_viewpoints_faces.csv, same columns as 05_viewpoints_canonical.csv
plus target_vlm (the original target) and target_source ("vlm", "face" for a generic
target, "face_role" for a role target).

Usage (from the project root, after recognize_faces.py):
    python src/apply_face_names.py
    python src/apply_face_names.py --min-score 0.45   # only confident face matches
    # after the prompt v3 rerun
    python src/apply_face_names.py --viewpoints data/processed/05_viewpoints_canonical_v3.csv \
        --output data/processed/07_viewpoints_faces_v3.csv
"""

from pathlib import Path
import argparse

import pandas as pd


PROJECT_ROOT = Path.cwd()
VIEWPOINTS_PATH = PROJECT_ROOT / "data" / "processed" / "05_viewpoints_canonical.csv"
FACES_PATH = PROJECT_ROOT / "data" / "processed" / "06_faces.csv"
FIGURES_PATH = PROJECT_ROOT / "data" / "reference" / "public_figures.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "07_viewpoints_faces.csv"

FEMALE_FIGURES = {
    "Yulia Tymoshenko", "Yulia Svyrydenko", "Iryna Vereshchuk", "Mariana Bezuhla",
    "Maria Zakharova", "Margarita Simonyan", "Valentina Matviyenko", "Kamala Harris",
    "Angela Merkel", "Giorgia Meloni", "Ursula von der Leyen", "Kaja Kallas",
}
# First words of a generic target, in Ukrainian (and a few Russian): woman, girl, young,
# other, one, older (feminine forms) / man, guy, boy, old, young, other, one (masculine).
FEMALE_HEADS = {"жінка", "женщина", "дівчина", "дівчинка", "молода", "інша", "одна", "старша"}
MALE_HEADS = {"чоловік", "чоловіка", "мужчина", "хлопець", "хлопчик",
              "старший", "старий", "молодий", "інший", "один"}


# Group words ("люди на вулиці", people in the street) describe several people, not one
# figure: never replaced. Plural forms of people, men, women, children, girls, boys,
# characters, two, others, older, young.
PLURAL_HEADS = {"люди", "людей", "чоловіки", "жінки", "діти", "дівчата", "хлопці", "персонажі",
                "двоє", "два", "інші", "старші", "молоді"}


# One person in a role: leader, president, politician, dictator, prime minister, chancellor,
# ruler, head. Plurals ("політики" politicians) are not roles of one person.
ROLE_WORDS = {"лідер", "президент", "політик", "диктатор", "прем'єр", "прем'єр-міністр",
              "канцлер", "правитель", "очільник", "керівник", "вождь"}


def role_group(target):
    """Group of figures a role target can take ("any", "russia", "ukraine", "world"), or None."""
    tokens = str(target).split()
    if len(tokens) == 1 and tokens[0] in ROLE_WORDS:
        return "any"
    if len(tokens) == 2 and tokens[1] in ROLE_WORDS:
        adjective = tokens[0]
        if adjective.startswith("російськ"):
            return "russia"
        if adjective.startswith("україн"):
            return "ukraine"
        # Other nationalities: іранський, американський, німецький, французький (Iranian, American,
        # German, French). Other adjectives ("політичний" political) do not restrict the figure.
        if adjective.endswith(("ський", "цький", "зький")):
            return "world"
        return "any"
    return None


def fits(target, figure, female):
    head = str(target).split()[0] if str(target).split() else ""
    if head in PLURAL_HEADS:
        return False
    if head in FEMALE_HEADS:
        return figure in female
    if head in MALE_HEADS:
        return figure not in female
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewpoints", type=Path, default=VIEWPOINTS_PATH, help="canonical viewpoint table")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--min-score", type=float, default=0.0,
                        help="use only faces matched with at least this score (default: all named faces)")
    parser.add_argument("--no-roles", action="store_true",
                        help="ablation (task 8): skip the second pass that replaces role words")
    args = parser.parse_args()

    viewpoints = pd.read_csv(args.viewpoints)
    faces = pd.read_csv(FACES_PATH)
    figures = pd.read_csv(FIGURES_PATH)
    female = set(figures.loc[figures["name_en"].isin(FEMALE_FIGURES), "name_uk"])
    group_of = dict(zip(figures["name_uk"], figures["group"]))

    faces = faces[faces["name"].notna() & (faces["name"] != "") & (faces["best_score"] >= args.min_score)]
    faces = faces.sort_values(["meme_id", "face_area"], ascending=[True, False])
    names_per_meme = faces.groupby("meme_id")["name"].agg(lambda s: list(dict.fromkeys(s)))

    viewpoints["target_vlm"] = viewpoints["target_canonical"]
    viewpoints["target_source"] = "vlm"
    for meme_id, names in names_per_meme.items():
        rows = viewpoints.index[(viewpoints["meme_id"] == meme_id)]
        already = set(viewpoints.loc[rows, "target_canonical"])
        free = [n for n in names if n not in already]
        for row in viewpoints.loc[rows].sort_values("viewpoint_index").index:
            if not viewpoints.at[row, "target_is_generic"]:
                continue
            match = next((n for n in free if fits(viewpoints.at[row, "target_canonical"], n, female)), None)
            if match is None:
                continue
            free.remove(match)
            viewpoints.loc[row, ["target_canonical", "target_is_proper", "target_is_generic", "target_source"]] = \
                [match, True, False, "face"]
        for row in viewpoints.loc[rows].sort_values("viewpoint_index").index:
            if args.no_roles:
                break
            group = role_group(viewpoints.at[row, "target_canonical"])
            if group is None:
                continue
            candidates = [n for n in free if group == "any" or group_of.get(n) == group]
            if len(candidates) != 1:
                continue
            free.remove(candidates[0])
            viewpoints.loc[row, ["target_canonical", "target_is_proper", "target_is_generic", "target_source"]] = \
                [candidates[0], True, False, "face_role"]

    viewpoints.to_csv(args.output, index=False)
    roles = viewpoints[viewpoints["target_source"] == "face_role"]
    replaced = viewpoints[viewpoints["target_source"] == "face"]
    print(f"Memes with recognized figures: {len(names_per_meme)} (min score {args.min_score})")
    print(f"Generic viewpoints replaced by a name: {len(replaced)} in {replaced['meme_id'].nunique()} memes")
    print(f"Generic viewpoints left: {int(viewpoints['target_is_generic'].sum())} "
          f"(was {int((viewpoints['target_source'] == 'face').sum() + viewpoints['target_is_generic'].sum())})")
    print(f"Role targets replaced by a name: {len(roles)}")
    for _, row in roles.iterrows():
        print(f"  {row['meme_id']}: {row['target_vlm']} -> {row['target_canonical']} | {row['aspect']}")
    print("Most common replacements: " + ", ".join(
        f"{n} ({c})" for n, c in replaced["target_canonical"].value_counts().head(12).items()))
    print("Examples:")
    for _, row in replaced.sample(min(8, len(replaced)), random_state=0).iterrows():
        print(f"  {row['meme_id']}: {row['target_vlm']} -> {row['target_canonical']} | {row['aspect']}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
