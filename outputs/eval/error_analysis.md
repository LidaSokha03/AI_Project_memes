# Error analysis (task 16): draft

Status: **draft, written before the human evaluation (task 6).** The verdicts below come
from looking at every meme of each cluster (MemeTT v3, `outputs/memett_ukr_v3/`) or at a
random sample of 9 memes (baselines). Check them against the task 6 ratings before using
them in the report. The other approaches (TM-FID, hybrid) still need their own examples.

Narratives are the p2 run (`outputs/narratives/memett_ukr_v3_qwen3-vl_30b-a3b-instruct_p2.jsonl`).
Meme IDs refer to `data/processed/03_metadata_ocr.csv`.

## Summary

| # | Approach | Cluster | Memes | Verdict | Main reason |
|---|---|---|---|---|---|
| 1 | MemeTT v3 | 30 трамп / обіцянка зупинити війну за 24 години | 8 | worked | one event-specific message |
| 2 | MemeTT v3 | 19 путін / відповідь на запитання про вторгнення | 10 | worked | one recurring joke, several templates |
| 3 | MemeTT v3 | 61 орбан / його позиція відносно інших лідерів | 6 | worked | rare figure, one stance |
| 4 | MemeTT v3 | 37 путін / діалог з Кім Чен Іном | 8 | worked (narrative too narrow) | one relationship, two partners |
| 5 | MemeTT v3 | 22 путін / заявлення про звільнення Азова | 9 | worked (label wrong) | aspect label from one meme |
| 6 | MemeTT v3 | 50 зеленський / управління країною | 6 | failed | **sarcasm read literally** |
| 7 | MemeTT v3 | 46 українські військові / військова ситуація | 6 | failed | **irony + wrong merge of targets** |
| 8 | MemeTT v3 | 21 зеленський / дія і думки в неприємній ситуації з жінкою | 9 | failed | **grouping by name only** |
| 9 | MemeTT v3 | 17 зеленський / жест, який він робить | 10 | failed | **name only + invented names** |
| 10 | image-only | 19 | 111 | failed | **grouping by drawing style / template** |
| 11 | text-only | 24 | 140 | failed | **grouping by language + OCR noise** |
| – | MemeTT v3 | 32 українці / реакція на смерть Папи Римського | 8 | mixed | narrative right, label and sentiment wrong |

## What worked

**1. Trump's "end the war in 24 hours" (cluster 30, 8 memes).** Every meme makes the same
point: Trump promised to end the war in a day and did not (clown make-up template, Drake
template, "Давай, закінчуй війну за 1 день", "Ну, я сказав це фігурально"). The memes use
different templates, so the cluster is held together by the message, not the picture.
Narrative: "Трамп обіцяв завершити війну, бо в США є інші пріоритети" (Trump promised to end
the war, because the US has other priorities). The claim is right, but the explainer comes from the
last panel of one meme (meme_010799), so it is not supported by the cluster.

**2. Putin's absurd explanations of the invasion (cluster 19, 10 memes).** The Tucker Carlson
interview ("Four billion years ago…"), "Мы же с НАТО воюем! — А Украина причём?", "Russia
has no borders!", "Где ступила нога русского солдата, то наше". Narrative: "Путін відповідає на
запитання про війну в Україні, використовуючи абсурдні та несправжні відповіді…" (Putin
answers questions about the war with absurd, false answers). Accurate and specific;
support "all".

**3. Orban as Putin's ally (cluster 61, 6 memes).** "Brokeback Mountain" with Orban and
Putin, "I'll be your mouse, my lord", Orban next to Horthy and Hitler, "Я с детства за
Украину!". Narrative: "Орбан відчуває симпатію до Путіна та відмовляється від підтримки
України" (Orban sympathises with Putin and refuses to support Ukraine). This is the kind of
narrative the project is after: a small, specific, repeated stance about a figure that the
VLM could name only because the face was recognized (target from faces + prompt v3).

**4. Putin depends on Kim Jong Un (cluster 37, 8 memes).** Lukashenko and Kim "Дай миллиард
долларов / снарядов", Putin visiting Pyongyang, "Help! I'm winning!". Two memes are about
Xi Jinping dominating Putin instead (meme_014220, meme_007812). Narrative: "Путін підкоряється
Кім Чен Іну" (Putin submits to Kim Jong Un): true for 6 of 8 memes. The shared idea is wider
("Putin depends on his authoritarian partners"), so the narrative is a little too narrow.

**5. Putin's broken promises (cluster 22, 9 memes).** "Взятие Киева за две недели",
"Мы отвели войска от Киева потому что…", "Putin: I have a plan… has left the game", "Скоро
четвертий рік, як я взяв Київ за три дні". Two memes do not fit (meme_009755, meme_008420).
Narrative: "Путін не виконує обіцянок, бо не зміг здійснити свої обіцянки…" (Putin does not
keep his promises, because he could not keep his promises): right claim, circular explainer.
**The cluster label is wrong:** "заявлення про звільнення Азова" (statement about freeing
Azov) is the aspect of one meme (meme_011683). MemeTT labels a cluster with its most common
aspect, and when every meme has a different aspect, one meme's aspect wins.

## What failed

**6. Sarcasm read literally (cluster 50, 6 memes).** The memes are pro-Ukrainian jokes at
Russia's expense: "Так хуёво как при Зеленском, в рф ещё не жили" (Russia has never lived
so badly as under Zelensky), the Kremlin burning with "каждый вечер наступает вдруг", Zelensky
and Zaluzhnyi as heroes in "save private raccoon". The VLM read them literally and gave
Zelensky a negative opinion every time ("життя в країні погане", life in the country is bad).
Narrative: "Зеленський відповідає за постійні вибухи…; Життя в Україні є поганим під
керівництвом Зеленського". **The narrative is the opposite of what the memes say.**

This is systematic, not one cluster: 80% of the 90 viewpoints about Zelensky are negative,
and so are 62% of those about Ukraine and 64% about Ukrainians, in a corpus of Ukrainian
memes. Overall, 218 of 248 narrative clusters are negative. The VLM's sentiment follows the
mocking tone of the meme, not the attitude to the target. Sentiment is part of the MemeTT
cluster key, so these errors also decide which memes end up together.

**7. Irony and a wrong merge (cluster 46, 6 memes).** Pro-Ukrainian memes (Storm Shadow
strikes, "ракети з боліт vs офігенні ППО", Gimli drinking with a Ukrainian flag), all marked
negative, plus a ballet photo with an Arabic caption whose target is "польські військові"
(Polish soldiers). Narrative: "Українські військові є неспроможними та непідготовленими,
бо вони виконують дії, як балерини" (Ukrainian soldiers are incompetent, because they move
like ballerinas). The explainer comes from the one meme that is not about Ukrainian soldiers.
The topic "українські військові" also took in "польські військові" (3 viewpoints) and
"корейські військові" (1): the embedding merge joins soldiers of different countries.
The war-side split only separates Ukraine from Russia, so it cannot stop this.

**8. Grouping by name only (cluster 21, 9 memes).** Nine unrelated Zelensky memes: "Leader /
Oppressor", Paddington before 24.02 and an Ewok after, "Приехал в Москву убивать", a call
log with Biden, the "I bet he's thinking about other women" template. The VLM gave each meme
its own aspect, so the aspect clustering had nothing in common to work with, and the memes
stayed together only because of the target and the (wrong) negative sentiment. The label and
the narrative ("Зеленський відчуває стрес, бо… його рот пахне", Zelensky is stressed because
his mouth smells) both come from one meme (meme_008065).

**9. Name only, plus invented names (cluster 17, 10 memes).** Same problem as cluster 21,
and three memes have no recognized face at all (meme_014691, meme_007890, meme_014272) but
still got the target "зеленський". meme_007890 shows Joseph Kobzon ("Жду нашей встречи"),
meme_014272 a singer with a Russian-flag armband, meme_014691 a cartoon baby ("МОЗZКАЛІ І
СВО"). The VLM names Zelensky when the meme is about the war and it can't tell who is in the
picture. Narrative: "Зеленський є актором, який виконує роль президента…" (Zelensky is an
actor playing the president): negative, which is wrong for most memes.

**10. Image-only baseline: grouping by drawing style (cluster 19, 111 memes).** The largest
image-only cluster is "cartoon or animal reaction picture": the wolf from "Ну, погоди!" on a
downed A-50, Winnie the Pooh on sanctions, the hamster "в атаку / в панічну атаку / в Актау",
a dog on power cuts, a cat reading Zaluzhnyi's book. The topics have nothing in common. CLIP
embeds what the picture looks like, and the meme's message is in the text, so image-only
clusters group by template and style.

**11. Text-only baseline: grouping by language and OCR noise (cluster 24, 140 memes).**
71% of the memes in the largest text-only cluster have Russian text, against 20% across all
clustered memes. Cluster 9 is 97% English. 15 of the 34 clusters are at least 80% one
language. Within cluster 24 the topics vary (Peskov's statements, Russia's new allies,
military fitness certificates). The OCR text also carries noise: "Новые заявления Пескова
подвезли! 0.0 0 0.0 00 0. 00" (the clown emojis read as zeros, meme_010024) and Latin letters
inside Russian words ("He замёрзла Европа… обманули Hac", meme_014049).

## Mixed case

**Cluster 32 (8 memes), "українці / реакція на смерть Папи Римського".** Most memes show
Ukrainians enjoying Russia's troubles (the cat by the fire "боже як гарно / трагедія в росії",
"нафтобаза в Феодосії", dancing "Будь який приліт на хуєросії"). Narrative: "Українці
відчувають задоволення від страждань Росії, бо це є справедливим покаранням за її агресію":
right. But the label comes from two copies of one Pope meme (the same template in Ukrainian
and English, meme_009296 and meme_009603), and the sentiment is "negative" although the memes
are gloating. A good narrative can sit on top of a bad label.

## Patterns

1. **Clusters work when one event or joke repeats across different templates** (Trump's 24
   hours, Putin's explanations, Orban and Putin). They fail when the only shared thing is
   the person (clusters 17, 21): a popular target with one-off aspects becomes a grab bag.
2. **Sarcasm and irony are the main source of wrong narratives.** The VLM labels
   pro-Ukrainian jokes as negative towards Ukraine (80% of Zelensky viewpoints negative). This
   flips narratives (cluster 50) and mixes memes by tone. A fix to test: ask for the
   *author's* attitude to the target rather than the tone, or drop sentiment from the
   cluster key.
3. **Labels and explainers often come from a single meme** (clusters 21, 22, 30, 32, 46). The
   label is the most common aspect, and with one-off aspects that is any meme's aspect. Use
   the narrative, not the label, in the report, and treat explainers with caution (as noted
   in the p2 review).
4. **Wrong names come from the VLM, not from face recognition** in the clusters we looked
   at: the VLM put Zelensky on memes with no recognized face (cluster 17). The face step
   adds names (cluster 61 works because of it) but does not stop the VLM from guessing.
5. **Canonicalization can over-merge:** soldiers of other countries join "українські
   військові" (cluster 46). The war-side split handles only Ukraine vs Russia.
6. **Baselines group by form, not message:** drawing style for image-only, language for
   text-only, with OCR noise on top. This is the main argument for the VLM-based approach.

## Still to do

- Compare these verdicts with the task 6 ratings; replace any cluster the annotators judge
  differently.
- Add examples for TM-FID and the hybrid approach (Lidiia).
- Optional: one example of a face-recognition error, if the annotation finds one (none in
  the clusters above).
