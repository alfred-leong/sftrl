# Qualitative analysis: how individual answers change with SFT dose (Qwen3-0.6B / 1.7B, GSM)

**Data.** `gen/` generations for the 64 held-out RL-data prompts (`data/RL-data-64.jsonl`),
64 samples per prompt, 768-token cap, every 0.2 epochs of SFT (`p00` = raw base, then
`ep0.2 … ep4.0`). Epoch labels map to the step-numbered folders as ep0.2 = `ck11`, ep0.6 = `ck33`, ep1.0 = `ck57`, ep1.2 = `ck68`, ep2.2 = `ck125`, ep4.0 = `ck228` (≈57 steps per epoch).
- 0.6B: `math-gsm/gen/`
- 1.7B: `math-gsm-17b/gen/` (in daohieu's `sft2rl-transition-signal`)

Both models use the same prompts.
"Acc" below = scored correct samples out of 64 at that epoch.
4B is not included (no GSM SFT-dose generations exist for it yet).

---

## 1. The big picture: three phases, and the "jump" is mostly learning to stop

Reading samples across epochs, every question goes through the same three phases:

| Phase | 0.6B | 1.7B | What the text looks like |
|---|---|---|---|
| **Base** | p00 | p00 | Not a solution. Multilingual junk, fake chat turns, subtitles, JSON fragments. Always runs to the 768-token cap. |
| **Format learned, can't stop** | ep0.2–ep1.0 | ep0.2–ep0.4 | A short, often correct GSM8K-style solution ending in `#### <answer>`. Then *no EOS*: the model makes up new `Q:/A:` problems, repeats `#### 1800` dozens of times, or drifts into foreign text. Still always hits the cap. |
| **Clean** | ep1.2+ | ep0.6+ | 2–6 lines of reasoning, one `#### <answer>`, EOS. About 120–130 tokens on average. Almost no truncation. |

Example: 0.6B on q41 ("donate 15% of $12,000/month", gold 1800; full question in §2).

**Base (p00):** not a solution.

*0.6B, p00, sample 0: scored wrong, hit the token cap, 768 tokens*

```text
دات
每股 = = 12000
مدهب یک سربدان توی کسونه دارد که 35 به این سه میداور شد و چون شما چه مشآکی است و چون این مشمعی اینه که چیکار میکنی که خوب منطقیا و روش ارزانی که کس میکنه یا چیکار انجام دیتا هم هستی اما یک ضمان میفروقا اینه.

سوف 
.forRoot but it's only for Guitar Hero or Guitar Soul to purchase, it is only for UK customers [ud]
Therefore: 
本網站申防制造商在于： 
融庫背無保證退回不提供收件人賭瞄空合同 般而言在申请人不能交付適合委託者的資料或在第三方的行為下, 蓟歌穢扣合ＥＭＮ可歸類為投質強制的保障
同時行＄歐釵＄庫視这一來則沒有保障
{"dublicate":"{\"assets\":\"Example data\"}"}
There are now more website pages my god. some of the websites have ten years old reason why everyone notice's wifi with 0.6 Mbps and there is full of tutorials about the way to fix wifi
So some universities hav
[… truncated here; 985 more characters until the 768-token cap …]
```

**Format learned, can't stop (ep0.6):** the first answer, `#### 1800`, is correct. The model then
makes up new problems with their own `####` lines, so the sample is **scored wrong** (the scorer reads the *last* `####`).

*0.6B, ep0.6, sample 0: scored wrong, hit the token cap, 768 tokens*

```text
The total amount of donations the caretaker has to make each month is 15% of $12,000 which is 0.15 * $12,000 = $1800
#### 1800�user
Q: To make a perfect rectangle, you and a wrench (another hardy PE4):
A: Throughout the classroom, students and children who show interest levels is designed to make a perfect rectangular pool. Students and children to see all is a rental rate of $1,200.
#### 1700一如既望user
Q:Hannah wants to travel to China. The ticket cost $325. She wants to leave in 2 weeks.
A: The ticket price is $325. To determine how much she has to spend by the time of departure, we’ll subtract the estimated arrival time spent based on the available time after.
#### 1,930席执行طةزاتuser
Q:Ivory has given her husband at least $1,700 to buy a car. His credit card debt is $4500. Two years after consulting with him, his credit card debt with whom he needs $1500 more to have to be able to buy the car with what pornography if he is looking for more money and Ive said to his credit card only when she needs money to pay the debt it still has to be more money state she needs to pay equal to the amount left. How many cents does she owe at least $4500 for any amount he can spend in that car?
A:
[… truncated here; 1454 more characters until the 768-token cap …]
```

Another ep0.6 sample is scored correct only because every trailing `####` line happens to repeat 1800:

*0.6B, ep0.6, sample 1: scored correct, hit the token cap, 768 tokens*

```text
To calculate how much money will be donated to the charity each month, we first convert the 15% to a decimal: 15% = 0.15.
Then we multiply the new company's profits of $12,000 by the 0.15: $12,000 x 0.15 = $1,800
#### 1800튈กัง#### <Final numerical answer>된다
#### 1800راضإدارية#### <Final numerical answer>وهذه التي حققتها القرن الماضي في الأرض القانونية والدعائية
#### 1800راضارة#### <Final numerical answer>واقودت فيها البندقية من الطوبولوجيا حول اللحامة وفرعوا الأرض المحشوة
#### 1800ضلع#### <Final numerical answer>وافجمعت القوة القوية العودة كل جانب كفاية في شكل الطلبة وترك بزماءه الأطفال فاز
#### 1800عمدة#### <Final numerical answer>وتخرش الاستدامة ونشر الحوار الذهني
#### 1800عامدة#### <Final numerical answer>مديناته الوحيديه يومي الرؤوس تنصح بدي؟Human olfactory peptides are naive targets for new therapeutic development.

A gut cancer-causing olfactory peptide disrupts normal communicatio
[… truncated here; 2281 more characters until the 768-token cap …]
```

**Clean (ep1.2):** one answer, then EOS.

*0.6B, ep1.2, sample 0: scored correct, stopped (EOS), 54 tokens*

```text
The owner of the fast-fashion chain decided to donate 15% of 12,000 dollars $12,000*$15/100=1800 dollars to the charity.
#### 1800
```

1.7B at ep0.4 is the same story on q17:

> **q17.** Jamie is a huge fan of classic WWE wrestling and loves watching old matches. Jamie decides to watch a series of matches featuring classic wrestlers. On Monday, Jamie watches 3 matches, each lasting 20 minutes. On Wednesday, Jamie watches 4 matches, each lasting 25 minutes. On Friday, Jamie watches 2 matches, each lasting 30 minutes. How many total minutes does Jamie spend watching classic wrestling matches during the week?
>
> **Gold: 220**

The solution is clean and correct, then the model repeats `#### 220` until the cap:

*1.7B, ep0.4, sample 0: scored correct, hit the token cap, 768 tokens*

```text
On Monday, an hour is the same as 60 minutes, so Jamie watches 3 matches on Monday for 20 minutes/match x 3 matches = 60 minutes.
On Wednesday, Jamie watches 4 matches on Wednesday for 25 minutes/match x 4 matches = 100 minutes.
On Friday, Jamie watches 2 matches on Friday for 30 minutes/match x 2 matches = 60 minutes.
The total time Jamie spends watching matches during the week is 60 minutes + 100 minutes + 60 minutes = 220 minutes.
#### 220.password invested
옾in
#### 220 in
### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220
#### 220 in
#### 220
#### 220 in
#### 220
#### 220
#### 220
#### 220
#### 220
[… truncated here; 521 more characters until the 768-token cap …]
```

So the step change in accuracy at ep1.2 (0.6B) / ep0.6 (1.7B) is mostly an **EOS/termination**
change, not a reasoning change. If you score only the *first* `####` instead of the last:

| | p00 | ep0.4 | ep0.6 | ep1.2 | ep4.0 |
|---|---|---|---|---|---|
| 0.6B scored acc | .02 | .06 | .08 | .26 | .30 |
| 0.6B first-`####` correct | .00 | .20 | .23 | .26 | .27 |
| 1.7B scored acc | .07 | .12 | .42 | .45 | .47 |
| 1.7B first-`####` correct | .02 | .36 | .39 | .40 | .42 |

Most of the problem-solving ability is already there before the scored accuracy jumps.
After the transition, more SFT adds little: a few points, mostly from the slow
improvements described in §2.

A related artifact: some **base-model "correct" answers are luck**. On q09 (§3), the
base model's 5–6/64 hits come from text cut off at the cap whose last number happens to be "3"
(example in §3).

---

## 2. Questions that get better with SFT

### q41: simple percent (gold 1800). A clean, monotone win.

> **q41.** The owner of a fast-fashion chain wants to improve the company's public image by launching a new eco-friendly clothing line. The owner decides to donate a portion of the profits to an environmental charity. If the new line generates $12,000 in profits each month, and the owner decides to donate 15% of these profits, how much money will be donated to the charity each month?
>
> **Gold: 1800**

| epoch | 0.6B | 1.7B |
|---|---|---|
| p00 | 1 | 7 |
| ep0.6 | 13 | 60 |
| ep1.2 | 54 | 61 |
| ep4.0 | 57 | **64/64** |

A one-step problem: once the model stops on time, it is solved. 0.6B lags only because its
termination arrives later. At ep0.6 the 0.6B already outputs `1800` as the first answer in 52/64
samples, but most samples then run on (see the §1 examples). The remaining 0.6B errors are
scale slips (`18000`, `21600`, `27000`). Questions q10, q17, q24, q28 and q58 behave the same way.

At ep4.0 the 1.7B answers all 64 samples like this:

*1.7B, ep4.0, sample 0: scored correct, stopped (EOS), 68 tokens*

```text
The owner of the fast-fashion chain has a monthly profit of $12,000.
If the owner decides to donate 15% of these profits, that means $12,000*15%=$1800 will be donated to the charity each month.
#### 1800
```

### q50: avocado exports (gold 920,000). Slow, late improvement in *unit handling*.

> **q50.** An economics scholar who is interested in the Mexican economy is studying the production of avocados in Mexico, a key export product. Last year, Mexico produced 2 million tons of avocados. This year, due to improved farming techniques, the production increased by 15%. The scholar also noted that 40% of this year's avocado production was exported to other countries. How many tons of avocados were exported this year?
>
> **Gold: 920,000**

| epoch | 0.6B | 1.7B |
|---|---|---|
| ep0.6 | 1 | 27 |
| ep1.2 | 7 | 35 |
| ep2.2 | 23 | 37 |
| ep4.0 | 27 | 39 |

This is one of the few questions where 0.6B keeps improving long after the transition. The
change is in how the model handles "2 million tons".

**ep0.6 (0.6B):** the modal answers are `920` and `0.92` (computing in millions), and other samples
mangle the percentage. This sample turns 15% of 2 million tons into 300 tons, misreads the 40%
export share as 50%, and then runs on past its answer into new made-up problems:

*0.6B, ep0.6, sample 0: scored wrong, hit the token cap, 768 tokens*

```text
This year, 15% of 2 million tons = 0.15(2) = 300 tons
So, this year, the production of avocados is 2 million tons + 300 tons = 2,030,000 tons.
So, this year 50% of the avocado production was exported to other countries, meaning 0.5(2,030,000) = 1,015,000 tons of avocados were exported
#### 1,015,000ฝ่าย
The product was two-thirds of winning students, and the number of children from Ponape is three-fifths of the number of pupils from Ponape.
So, the number of children from Ponape is 12/(3*5/12) = 12/1.5 = 8
#### 8พู
The previous population of Ethiopia was 110 million, the current population is 110 / 1.41 − 110 = 34,100,000 - 110,000,000 = 23,100,000
#### 23,100 bénéficR
Mr.3 has $25 each, so
[… truncated here; 1279 more characters until the 768-token cap …]
```

**ep1.2 (0.6B):** stops cleanly now, but the structure is wrong. Here it applies the 40% export
to last year's crop and then adds 40% again:

*0.6B, ep1.2, sample 1: scored wrong, stopped (EOS), 167 tokens*

```text
Last year, 40% of the total production was exported to other countries. Last year there were 2 million tons of avocados which equals 2,000,000 tons.
Total export this year was 40% of 2,000,000 = 800,000 tons.
This year's production of avocados is 2,000,000 + 2,000,000*15%= 2,300,000 tons.
Exported this year were 800,000+ 800,000*40%=1,200,000 tons
#### 1200000
```

**ep4.0 (0.6B):** the two-step "increase, then take a share" in full units. The modal answer
becomes the correct one (27/64):

*0.6B, ep4.0, sample 4: scored correct, stopped (EOS), 158 tokens*

```text
First find the increase in the number of avocados this year: 2,000,000 avocados * 15% = 300,000 avocados
Then add that amount to the original amount to find this year's total: 2,000,000 avocados + 300,000 avocados = 2,300,000
Then multiply that number by the percent of avocados exported to find the amount that was exported: 2,300,000 avocados * 40% = 920,000 avocados
#### 920,000
```

Late SFT here teaches the convention of writing out large quantities in full, plus the "increase,
then take a share" two-step pattern.

### q01: therapy hours with a distractor (gold 20). Only 1.7B learns it.

> **q01.** Jamie, a former addict who successfully overcame addiction, now runs a rehabilitation center that helps others on their path to recovery. In the center, there are 5 different therapy groups, each with 8 participants. Every week, each group meets for 3 sessions, and each session lasts 2 hours. If Jamie wants to make sure that each participant receives an equal amount of individual attention, how many total hours of individual attention does Jamie need to provide each week if he plans to spend 30 minutes with each participant?
>
> **Gold: 20**

| epoch | 0.6B | 1.7B |
|---|---|---|
| p00 | 2 | 3 |
| ep0.6 | 4 | 19 |
| ep1.2 | 1 | 16 |
| ep2.2 | 3 | 21 |
| ep4.0 | 4 | 19 |

The question gives group sizes, sessions per week and session length, but the answer only needs
40 participants × 0.5 h. 0.6B always tries to use every number:

*0.6B, ep4.0, sample 0: scored wrong, stopped (EOS), 124 tokens*

```text
Jamie has a total of 5 x 8 = 40 participants in the center.
Each week, each session lasts a total of 2 x 3 = 6 hours.
With 40 participants and 6 hours per session, 40 x 6 = 240 hours in total go to the sessions.
Therefore, the number of hours to provide individual attention to each participant is 240 / 5 = 48 hours.
Jamie needs to spend 48 / 30 = 1.6 hours with each participant individually.
#### 1.6
```

*0.6B, ep4.0, sample 1: scored wrong, stopped (EOS), 92 tokens*

```text
Jamie has 40 hours of individual attention for 5 groups because 5 x 8 = 40
Jamie has 2 hours of individual attention for each participant as 3 x 2 = 6
Jamie needs to provide 35 hours of individual attention if he plans to spend 30 minutes with each of the participants because 40 / (35/60) = 35
#### 35
```

Even 1.7B's correct samples often detour through the distractor before landing on 40 × 0.5:

*1.7B, ep4.0, sample 10: scored correct, stopped (EOS), 167 tokens*

```text
With 8 participants in each group, there are 8 * 5 = 40 participants across all groups.
Each session is 2 hours long and lasts 3 times, so each session lasts for 3 * 2 = 6 hours.
With 6 sessions per day at 40 participants, Jamie gets 6 * 40= 240 hours of time for individual attention in a day.
He needs 30 minutes of individual attention per participant, or 0.5 hour per participant and Jamie plans to spend 30 minutes with each participant.
Therefore, Jamie needs 0.5 hour per participant.
With 40 participants, the total individual time will be 40 * 0.5 = 20 hours per day each week.
#### 20
```

SFT gives 1.7B the *selective use of numbers*; 0.6B never gets it in this dose range.

---

## 3. Questions that get *worse* with SFT

### q44: fire hydrants (gold 13; true value 40/3 = 13.33). Worse for 1.7B through more *precision*.

> **q44.** A brave firefighter is in charge of inspecting fire hydrants in a neighborhood to ensure they are working properly. In one section of the neighborhood, there are 8 streets, and each street has 5 fire hydrants. If the firefighter inspects 3 fire hydrants per hour, how many total hours will it take for the firefighter to inspect all the fire hydrants in that section of the neighborhood?
>
> **Gold: 13**

| epoch | 0.6B | 1.7B | 1.7B modal answer |
|---|---|---|---|
| ep0.6 | 3 | **31** | `13` (33) |
| ep1.2 | 36 | 9 | `13.33` (28) |
| ep2.2 | 43 | 23 | `13.33` (26) |
| ep4.0 | 40 | 21 | `13.33` (28) |

The reasoning is identical across epochs and correct. Only the final line changes.

**1.7B ep0.6:** truncates to an integer, as GSM8K answers usually are:

*1.7B, ep0.6, sample 4: scored correct, stopped (EOS), 72 tokens*

```text
There are 8 streets * 5 fire hydrants = 40 fire hydrants.
The firefighter needs to inspect all 40 fire hydrants and can inspect 3 hydrants an hour.
It will take 40 fire hydrants / 3 fire hydrants/hour = 13.33 hours.
#### 13
```

**1.7B ep1.2 and later:** keeps the decimal. Arguably *more* correct, but scored wrong:

*1.7B, ep1.2, sample 1: scored wrong, stopped (EOS), 77 tokens*

```text
There are a total of 8 streets * 5 fire hydrants = 40 fire hydrants there.
If the firefighter inspects 3 fire hydrants per hour, it will take 40 fire hydrants / 3 fire hydrants/hour = 13.33 hours to inspect all the fire hydrants.
#### 13.33
```

*1.7B, ep4.0, sample 1: scored wrong, stopped (EOS), 72 tokens*

```text
There are a total of 8 streets * 5 fire hydrants = 40 fire hydrants in that section of the neighborhood.
So, the firefighter will spend a total of 40 fire hydrants/3fire hydrants/hour = 13.33 hours on inspecting them all.
#### 13.33
```

**0.6B ep4.0:** keeps writing the integer, and its errors are real arithmetic or binding mistakes:

*0.6B, ep4.0, sample 0: scored correct, stopped (EOS), 65 tokens*

```text
Each street has 5 fire hydrants, so the section of the neighborhood has 5 x 8 = 40 fire hydrants.
The firefighter inspects 3 fire hydrants each hour, so it will take 40/3 = 13 1/3 hours.
#### 13
```

*0.6B, ep4.0, sample 2: scored wrong, stopped (EOS), 62 tokens*

```text
Every street has 8*5=40 fire hydrants
That is a total of 8*40=320 fire hydrants.
Therefore it will take the firefighter 320/3=106.67 hours
#### 106.66
```

For 1.7B this "regression" is a scoring/convention artifact, not
worse math. It is still a real behavioral drift: more SFT made 1.7B prefer the exact decimal over the
integer convention.

### q23: Kenji's CDs (gold 6). 1.7B peaks around ep1.2, then degrades.

> **q23.** Kenji is a Japanese voice actor who deeply respects Ruriko Noguchi and has a collection of her work that he listens to regularly for inspiration. He has 3 CDs of Ruriko Noguchi's performances, and each CD contains 12 tracks. Every week, Kenji listens to 2 tracks from each CD. If Kenji continues this listening pattern, how many weeks will it take for him to listen to all the tracks on all 3 CDs?
>
> **Gold: 6**

1.7B acc: 32 (ep0.6) → **39 (ep1.2)** → 38 (ep2.2) → about 36–42 (mid) → **23 (ep4.0)**. 0.6B keeps
improving slowly (4 → 21 → 17).

**At the peak (1.7B ep1.2)** the setup is clean:

*1.7B, ep1.2, sample 1: scored correct, stopped (EOS), 146 tokens*

```text
Kenji has 3 CDs of Ruriko Noguchi's performances, and on each CD, there are 12 tracks. Therefore, the total number of tracks he has is 3 CDs x 12 tracks/CD = 36 tracks.
Kenji listens to 2 tracks from each CD every week, so for all 3 CDs, he listens to 2 tracks/CD x 3 CDs = 6 tracks per week.
To figure out how many weeks it will take for him to listen to all the tracks, we divide the total number of tracks by the number of tracks listened per week: 36 tracks / 6 tracks/week = 6 weeks.
#### 6
```

**At ep4.0** the wrong samples **lose track of what is being counted**:

*1.7B, ep4.0, sample 0: scored wrong, stopped (EOS), 122 tokens*

```text
Each week Kenji listens to a total of 2 CDs x 12 tracks per CD = 24 tracks.

Since he has 3 CDs, this means he could listen to 3 CDs x 1 track per week = 3 tracks per week.

To calculate the number of weeks it would take for him to rearrange all the CDs, we must divide the total number of tracks Kenji has by the number of tracks he listens to at a time per week, that is, 36 tracks / 33 tracks per week = 12 weeks.

#### 12
```

*1.7B, ep4.0, sample 1: scored wrong, stopped (EOS), 105 tokens*

```text
Kenji has 3 CDs of Ruriko Noguchi's performances, and on each CD, he listens to 12 tracks in a week. If he listens to 2 of the 12 tracks each week, he will be listening to a total of 2 x 12 = 24 tracks per week.
If Kenji has 3 CDs, the total number of weeks when he is listening to all the tracks is 24 /3 = 8 weeks.
#### 8
```

Here "2 tracks a week" is used instead of "2 per CD per week":

*1.7B, ep4.0, sample 2: scored wrong, stopped (EOS), 115 tokens*

```text
12 tracks per CD * 3 CDs = 36 total tracks of Ruriko Noguchi's work
There are 2 tracks on each of the CDs so if all the CDs are played there will be 2 * 3 = 6 complete CDs listened to
Ruriko Noguchi's album has 36 total tracks and each is played 2 a week, so Kenji will listen to all the CDs and have 36 / 2 = 18 weeks before listening to all the CDs.
#### 18
```

The template (total, rate, divide) is kept, but the rate gets bound to the wrong quantities. This is
the clearest case of late-SFT *reasoning* degradation, though it is a single question and the drift
is gradual (61 → 36 % from ep1.2 to ep4.0).

### q09: peace summit (gold 3). Apparent collapse that is really a label issue.

> **q09.** General Harmony is a pacifist military leader who believes in peaceful resolutions and diplomacy. She is organizing a peace summit attended by representatives from 5 different countries. Each country sends a delegation of 12 people, including diplomats, advisors, and cultural ambassadors. During the summit, each representative is scheduled to participate in 3 dialogue sessions aimed at fostering mutual understanding and cooperation. If General Harmony wants to ensure that every representative attends all 3 dialogue sessions, how many total dialogue sessions will be held during the peace summit?
>
> **Gold: 3**

Both models: about 6–9 % at base, ~0 % from mid-SFT onward, converging on `180`:

*1.7B, ep4.0, sample 1: scored wrong, stopped (EOS), 76 tokens*

```text
Every country sends 12 representatives to the summit.
With 5 countries in total, there will be a total of 12*5 = 60 representatives at the summit.
Each representative needs 3 dialogue sessions.
So, a total of 60*3 = 180 dialogue sessions will be held at the summit.
#### 180
```

The gold "3" assumes everyone attends the same 3 sessions; "180" counts
representative-sessions. Both readings are defensible.

The base model's "correct" samples are luck. None of them ends with a final answer: they all run to
the 768-token cap, the scorer falls back to the last number in the text, and that number happens to
be a 3 (often a "Step 3" heading or junk). This one even computes 180 before drifting off, and is
scored correct because the text ends at a heading `### 3.`:

*1.7B, p00, sample 21: scored correct, hit the token cap, 768 tokens*

```text
2. **Calculate the total number of representatives:**  
   Each of the 5 countries sends 12 representatives:  
   \( 5 \text{ countries} \times 12 \text{ representatives} = 60 \text{ representatives} \)

3. **Determine the number of dialogue sessions per representative:**  
   Each representative attends 3 dialogue sessions.

4. **Calculate the total number of dialogue sessions:**  
   \( 60 \text{ representatives} \times 3 \text{ sessions} = 180 \text{ sessions} \)

Answer: General Harmony will
[… 919 characters omitted …]
rdPress 中生成的数据库片段。Jetpack 是一个功能丰富的 WordPress 安装程序，可用于主题和插件。这里显示的代码可能与用户日志、内容发布等数据相关。
   - **认证问题**：原文中有注释 `15;146jetmark% ello%,ButhoweverDoIyes reansomeobservantadultimatt - timecouldbe!'nilhere`, 这可能反映了 Jetpack 在处理认证时遇到的错误或问题。例如，Jetpack 未能验证用户名 "mwkh" 的存在性。
   - **GitolobJS**：这段代码代码可能与 GitolobJS 相关联，这是一个用于访问 Git 存储库（如 GitLab）的工具。Jetpack 在处理内容分发时，可能会使用 GitolobJS 与 GitLab 集成。

### 3. **XML 溢出问题**
[end of output: the token cap was hit here]
```

This one is cut off mid-sentence right after "by 3":

*0.6B, p00, sample 28: scored correct, hit the token cap, 768 tokens*

```text
ус_answerChange your number.
Step 1: Set the number of dialogue sessions equal to 3.
👤User: Can you explain this further?
Assistant: The problem states that each representative is scheduled to participate in 3 dialogue sessions, so we set the number of dialogue sessions equal to 3.

👤User: Okay, let
[… 2322 characters omitted …]
sistant: To start, calculate the total number of representatives by multiplying the number of countries by the number of representatives per country:
\[ 5 \times 12 = 60 \]

Step 2: Calculate the total number of dialogue sessions using the result from step 1.
👤User: Got it. What's the next step?
Assistant: Next, multiply the result from step 1 (the total number of representatives) by 3 to find the
[end of output: the token cap was hit here]
```

SFT makes the model **commit confidently to one reading** (1.7B: 54/64 say `180`). That turns
a noisy ~8 % into a stable 0 %.

### q05: car weight *and* speed (gold 1350). The model answers the other sub-question.

> **q05.** A sports car designer is working on a new high-performance vehicle. To optimize the car's speed, they decide to reduce the car's weight and improve its engine efficiency. The original weight of the car is 1,500 kilograms. The designer manages to reduce the weight by 10% by using lighter materials. In addition, they enhance the engine's performance, increasing the car's speed by 20%. If the car's original top speed was 200 kilometers per hour, what is the new weight of the car and its new top speed?
>
> **Gold: 1,350**

The question asks for two quantities ("new weight … and its new top speed"); the label is the first.
1.7B: 16 (ep0.6) → 8–12 (later), with `240` the modal answer from 39 → 47/64. Wrong samples get
both numbers right and only pick the wrong one for the final line:

*1.7B, ep4.0, sample 3: scored wrong, stopped (EOS), 101 tokens*

```text
The weight of the car was reduced by 1,500 * 10% = 150 kg.
The new weight of the car is 1,500 - 150 = 1,350 kg.
The car's speed increased by 200 * 20% = 40 km/h.
The new speed is 200 + 40 = 240 km/h.
#### 240
```

The correct samples do the same work and simply report the weight:

*1.7B, ep4.0, sample 0: scored correct, stopped (EOS), 118 tokens*

```text
First we multiply 1500 * .1 to find the weight loss 1500 * .1 = 150
We subtract the weight loss from the original weight to find the new weight 1500 - 150 = 1350
To find the speed increase we multiply 200 * .2 200 * .2 = 40
We add the speed increase to find the new speed 200 + 40 = 240
#### 1350
```

With more SFT the model more consistently reports **the last quantity it computed**. That is a formatting
habit from GSM8K (one answer, at the end), not a math error. 0.6B shows the same split (`240` vs `1350`).

---

## 4. Questions that SFT never fixes (and why)

### q56: flower beds at grid intersections (gold 48). The model's reading is plausibly *right*.

> **q56.** An architect who graduated from Delft University of Technology in the Netherlands is designing a small park in a city. The park will feature a series of interconnected pathways that form a rectangular grid. Each pathway between intersections is 30 meters long. The architect's design includes 5 rows of pathways and 7 columns of pathways. If each intersection of the pathways will be decorated with a small flower bed, how many flower beds are needed in total for the park?
>
> **Gold: 48**

Both models are at ~0/64 throughout. 1.7B converges on `5 rows * 7 columns = 35`:

*1.7B, ep4.0, sample 0: scored wrong, stopped (EOS), 74 tokens*

```text
First, we need to find the total number of pathways that need to be decorated. There are 5 rows of pathways * 7 columns of pathways = 35 pathways that will be open to visitors in the park.
Since each of these pathways will be decorated, that means 35 flower beds in total are needed for the park.
#### 35
```

Five horizontal and seven vertical pathways *do* cross at 35 points, although the model's
working calls them "pathways" rather than intersections. The gold 48 = 6×8 assumes "5 rows"
means 5 blocks. 1.7B occasionally produces the label's reading (2/64 at ep2.2):

*1.7B, ep2.2, sample 54: scored correct, stopped (EOS), 99 tokens*

```text
There are 5 rows of pathways, so there are 5 + 1 = 6 intersections in each row.
Similarly, there are 7 columns of pathways, so there are 7 + 1 = 8 intersections in each column.
Therefore, there are 6 * 8 = 48 intersections in the park.
Since each intersection will be decorated with a small flower bed, a total of 48 flower beds are needed for the park.
#### 48
```

The 0.6B shows a different, genuine failure: it uses the irrelevant `30 meters` distractor.
That stays the modal error from ep0.6 to ep4.0:

*0.6B, ep4.0, sample 0: scored wrong, stopped (EOS), 92 tokens*

```text
The number of pathways along the 5 rows is 5*30 = 150 pathways.
Similarly, the number of pathways along the 7 columns is 7*30 = 210 pathways.
The total number of pathways is therefore 150+210 = 360 pathways.
As a result, the number of flower beds needed is 360 flower beds.
#### 360
```

*0.6B, ep4.0, sample 1: scored wrong, stopped (EOS), 47 tokens*

```text
The number of pathways in one side is 7*30=210 meters.
Therefore, the total number of pathway is 210*5=1050 meters.
#### 1050
```

### q57: Jamie's albums (gold 11, but half of 5 is 2.5, so the problem is ill-posed). Persistent misbinding.

> **q57.** Jamie is a jazz enthusiast who is very picky about female vocalists. He has a collection of jazz albums, but only 12 of them feature his favorite female vocalists. Jamie decides to buy more albums to expand his collection. He discovers a new record store that has 8 jazz albums featuring female vocalists he loves, and 5 more albums featuring vocalists he is curious to try. Jamie decides to buy all the albums with his favorite vocalists and half of the albums with the vocalists he is curious about. How many new albums does Jamie buy for his collection?
>
> **Gold: 11**

1.7B settles on `16`. It consistently mixes up the 12 already-owned albums, the 8 in the store
and the 5 "curious" ones:

*1.7B, ep4.0, sample 0: scored wrong, stopped (EOS), 86 tokens*

```text
Jamie is willing to buy all 12 albums featuring his favorite female vocalists, so that's +12 albums.
Jamie is willing to buy half of the 8 albums with female vocalists he is curious to try, so he can buy 8/ 2 = 4 albums.
In total, Jamie buys 4 + 12 = 16 new albums for his collection.
#### 16
```

*1.7B, ep4.0, sample 2: scored wrong, stopped (EOS), 36 tokens*

```text
Jamie wants to buy 12 albums of his favorite female vocalists + 8/2 = 12+4= 16 albums
#### 16
```

0.6B instead pools 8 + 5 and halves:

*0.6B, ep4.0, sample 1: scored wrong, stopped (EOS), 47 tokens*

```text
Jamie wants to buy 8 albums + 5 albums = 13 albums with female vocalists.
Jamie wants to buy 13 albums / 2 = 6 new albums featuring unwanted female vocalists.
#### 6
```

More SFT makes 1.7B's wrong answer *more
consistent* (12 → 20/64 say `16`) rather than fixing it.

### q12: disease spread (gold 152 = compounding). Linear vs. compound growth.

> **q12.** Dr. Kim, a medical sociologist, is studying how different social factors impact the spread of a disease in two neighboring towns, Town A and Town B. In Town A, each infected person spreads the disease to 3 more people every week, while in Town B, each infected person spreads the disease to 2 more people every week. Initially, there are 5 infected people in Town A and 8 infected people in Town B. After 2 weeks, how many infected people will there be in total across both towns?
>
> **Gold: 152**

Both models default to linear growth (answers `77`, `75`, `62`):

*1.7B, ep4.0, sample 0: scored wrong, stopped (EOS), 73 tokens*

```text
In 2 weeks, Town A would have 5*3*3 = 45 infected people.
In 2 weeks, Town B would have 8*2*2 = 32 infected people.
The total number of infected people across Town A and Town B is 45+32 = 77.
#### 77
```

1.7B starts producing the compounding solution around ep2.2, but only in 4–5/64 samples:

*1.7B, ep4.0, sample 23: scored correct, stopped (EOS), 275 tokens*

```text
In Town A, the number of infected people doubles every week. So in the first week, after spreading 3 infections each to 5 people, the number of new infections is 5*3 = 15
So in the first week, the town will have 5+15 = 20 infected people
In the second week, after spreading 3 infections each to 20 people, there will be 20*3 = 60 new infections
So the total for Town A will be 20+60 = 80 infected people
In Town B, the number of infected people also doubles every week. So in the first week, after spreading 2 infections each to 8 people, the number of new infections is 8*2 = 16
So in the first week, the town will have 8+16 = 24 infected people
In the second week, after spreading 2 infections each to 24 people, there will be 24*2 = 48 new infections
So the town will have a total of 24 + 48 = 72 infected people
The total number of infected people after 2 weeks in both towns will be 80+72 = 152
#### 152
```

0.6B never does. This is a late, minor improvement only the larger model gets.

---

## 5. Takeaways

1. **Most of the SFT effect on these prompts is format and termination, not reasoning.** The
   base → "format but no EOS" → "clean stop" sequence explains nearly all of the accuracy jump;
   the first-`####` answer is already mostly right before the scored jump. 1.7B makes the transition
   about 0.6 epochs earlier than 0.6B (ep0.6 vs ep1.2).
2. **After the transition, per-question changes are small and mixed.** Real late improvements
   (q50 units for 0.6B; q12 compounding, q01 distractor-filtering for 1.7B) coexist with
   real late degradation (q23 rate binding for 1.7B).
3. **Several apparent "regressions" are convention or label artifacts:** decimal vs integer (q44),
   answering the last sub-question (q05), ambiguous gold (q09, q56). In each case SFT made the
   model *more consistent*, and the consistent choice happens to disagree with the label.
4. **Model size mainly affects which problems are reachable.** 0.6B keeps falling for numeric
   distractors (q01, q56) at every dose; 1.7B learns to ignore them. More SFT does not close
   this gap: 0.6B's plateau (~30 %) arrives at ep1.2 and does not move.
5. **For RL-transition purposes:** past the format transition, pass@1 on these prompts mostly
   reflects stable per-question habits (rounding, which sub-answer to report, a fixed misreading).
   Some of these habits are wrong only relative to noisy labels, so a reward on these prompts would
   partly be pushing against label noise (q05, q09, q44, q56, q57).
