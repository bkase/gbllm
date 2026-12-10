# Wave 3 — MoE-8 Hybrid Screen (5-block vs 6-block, 3,000-step Hard-QAT)

All runs were produced by `run_hybrids.py --run <preset>` (seed 0, 3,000 steps, distilled Off→Hard QAT,
seq 256 × 64 lanes, teacher `teacher_scifi_tx640`), with final metrics from the full bench under Hard QAT.
Raw JSONs: `hybrid_<preset>_s0_3000.json`. The copy-pointer variant writes the distinct file
`hybrid_b5_split_use_copy_pointer-True_s0_3000.json`, so it does not overwrite the plain `b5_split` file.
Log: `wave3_moe8.log`. (The first `b5_split --copy-pointer` attempt failed with an argparse error caused
by zsh not word-splitting the arguments. It was rerun on its own and finished with rc=0.)

## 1. Quality table (E=8, 3k steps, Hard QAT)

`Δ` is measured against `baseline_moe8_3k` (6-block MT4 E=8, val_ce 2.1272). `baseline_flagship_e27` is
the 24.3M production student, included for reference.

| run | params | val_ce | Δ vs moe8 | bpb | fresh_ce | rec16 | rec64 | 1stCE | pos0-31 | d2 | d3 | rep4 | ent | steps/s | wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_flagship_e27 | 24,283,008 | 1.9110 | -0.2162 | 0.8943 | 1.9807 | 4.164 | 4.042 | 3.675 | 2.481 | 0.880 | 0.973 | 0.000 | 0/7 | 0.00 | 0.0m |
| baseline_moe8_3k (6-blk MT4) | 7,385,472 | 2.1272 | +0.0000 | 0.9955 | 2.1648 | 4.384 | 4.276 | 3.977 | 2.437 | 0.886 | 0.979 | 0.000 | 0/7 | 3.91 | 13.5m |
| b5_control | 6,199,680 | 2.1769 | +0.0497 | 1.0187 | 2.2152 | 4.464 | 4.324 | 4.060 | 2.488 | 0.820 | 0.933 | 0.000 | 0/7 | 4.43 | 11.4m |
| b5_fast | 6,445,704 | 2.1492 | +0.0220 | 1.0058 | 2.2142 | 3.976 | 4.117 | 4.098 | 2.595 | 0.803 | 0.932 | 0.011 | 0/7 | 3.44 | 14.8m |
| b5_fast_copy | 6,470,475 | 2.1433 | +0.0161 | 1.0030 | 2.2086 | 3.775 | 4.227 | 4.105 | 2.591 | 0.775 | 0.894 | 0.037 | 1/7 | 3.27 | 15.6m |
| b5_split | 6,339,192 | 2.0823 | -0.0449 | 0.9744 | 2.1565 | 3.710 | 4.095 | 4.044 | 2.591 | 0.867 | 0.955 | 0.000 | 1/7 | 3.30 | 15.4m |
| b5_split+copy | 6,363,963 | 2.0750 | -0.0522 | 0.9710 | 2.1498 | 3.585 | 4.113 | 4.038 | 2.595 | 0.829 | 0.950 | 0.006 | 0/7 | 3.16 | 16.2m |
| b6_max | 7,525,240 | 2.0364 | -0.0907 | 0.9530 | 2.1176 | 3.251 | 3.689 | 4.028 | 2.571 | 0.817 | 0.956 | 0.006 | 0/7 | 3.07 | 16.6m |

Columns: rec16 / rec64 = recall CE at distances 16–63 and 64–255. 1stCE = CE on the first occurrence of a
rare entity. pos0-31 = CE on the first 32 positions. d2 / d3 / rep4 = distinct-2, distinct-3 and repeat
4-gram over the 8 generation prompts. ent = entity hits on prompts 6–8.

Pre-flip (float) val_ce for comparison: moe8 2.1739 · b5_control 2.1920 · b5_fast 2.1811 · b5_fast_copy 2.1574 ·
b5_split 2.1363 · b5_split+copy 2.1191 · b6_max 2.1112.

### Decomposition

| step | Δ val_ce | Δ rec16 | Δ rec64 |
|---|---:|---:|---:|
| drop block 6 (moe8 → b5_control) | **+0.0497** | +0.080 | +0.048 |
| + ext decay + token-KV direct reads (control → b5_fast) | −0.0277 | −0.488 | −0.207 |
| + copy pointer on b5_fast (fast → fast_copy) | −0.0059 | −0.201 | +0.110 |
| + ext decay + projected split 2+2 (control → b5_split) | **−0.0946** | −0.754 | −0.229 |
| + copy pointer on b5_split (split → split+copy) | −0.0073 | −0.125 | +0.018 |
| b5_split → b6_max (6th block **and** L128, confounded) | −0.0459 | −0.459 | −0.406 |

## 2. Modeled DMG budget (`run_hybrids.py --budgets --experts N`, cost_model)

Production reference: E=27 × 6 = **10.614 s/tok**, 512 banks (2 gen tiles). E=16 × 6 = **9.509 s/tok**, 418 banks.
p15 = modeled seconds to first sampled token after a 15-token prompt (prefill + 1 token).

| design | E | s/tok | Δ vs prod | ROM banks | gen tiles | WRAM B | SRAM B | p15 s | fits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| b5_control | 27 | 8.541 | −2.073 | 504 | 6 | 0 | 0 | 10.9 | ✅ |
| b5_fast | 27 | 8.748 | −1.866 | 506 | 6 | 952 | 4,608 | 11.1 | ✅ |
| b5_fast_copy | 27 | 8.907 | −1.707 | 507 | 6 | 2,123 | 4,608 | 100.5 | ✅ |
| b5_split | 27 | 9.819 | −0.795 | 508 | 6 | 952 | 4,608 | 70.6 | ✅ |
| b5_split+copy | 27 | 9.978 | −0.636 | 508 | 6 | 2,123 | 4,608 | 116.5 | ✅ |
| b6_max | 27 | 12.340 | **+1.726** | 512 | **1** | 1,464 | 9,216 | 73.1 | ✅ (no spare banks) |
| b5_control | 26 | 8.537 | −2.077 | 493 | 6 | 0 | 0 | 10.9 | ✅ |
| b5_fast | 26 | 8.745 | −1.869 | 495 | 6 | 952 | 4,608 | 11.1 | ✅ |
| b5_fast_copy | 26 | 8.904 | −1.710 | 496 | 6 | 2,123 | 4,608 | 100.4 | ✅ |
| b5_split | 26 | 9.816 | −0.798 | 497 | 6 | 952 | 4,608 | 70.6 | ✅ |
| b5_split+copy | 26 | 9.975 | −0.639 | 497 | 6 | 2,123 | 4,608 | 116.5 | ✅ |
| b6_max | 26 | 12.076 | +1.462 | 510 | 2 | 1,464 | 9,216 | 72.8 | ✅ |
| b5_control | 16 | 8.487 | −1.022 (vs E16 prod) | 379 | 6 | 0 | 0 | 10.8 | ✅ |
| b5_fast | 16 | 8.695 | −0.814 | 381 | 6 | 952 | 4,608 | 11.0 | ✅ |
| b5_fast_copy | 16 | 8.854 | −0.655 | 382 | 6 | 2,123 | 4,608 | 99.6 | ✅ |
| b5_split | 16 | 9.766 | +0.257 | 383 | 6 | 952 | 4,608 | 70.0 | ✅ |
| b5_split+copy | 16 | 9.924 | +0.415 | 383 | 6 | 2,123 | 4,608 | 115.6 | ✅ |
| b6_max | 16 | 10.975 | +1.466 | 422 | 6 | 1,464 | 9,216 | 71.3 | ✅ |

Notes:
- `b6_max` with the copy pointer does **not** fit WRAM (2,635 B, `fits_wram=false`) at any E.
- Projected (deep-residual) Hopfield writes and the copy pointer both require a full forward pass for every
  prompt token, so the 15-token prefill grows from ~11 s to ~70–117 s. Token-KV (`b5_fast`) keeps prefill at
  the embedding+state cost. This is the main hidden cost of `b5_split` and `b6_max`.
- At E=27 the 6-block MaxIQ consumes all 512 banks and falls back to 1 generated head tile, which is why it is
  slower than production. At E=26 it gets 2 tiles (12.08 s). At E=16 it gets 6 tiles (10.98 s).

## 3. Sci-Fi story continuations (prompts 4–8, top-k 4, T 0.6, 64 new tokens)

### Prompt 4

- **baseline_flagship_e27** (d2 0.96, rep4 0.00): The robot opened a door to new worlds. They had a new home. It was a special place, but it was filled with laughter and joy. ⏎  ⏎ As the sun began to set, they knew it was time to go home. "Thank you for the adventure!" it said. The girl waved
- **baseline_moe8_3k (6-blk MT4)** (d2 0.89, rep4 0.00): The robot opened a door. The door opened, and a tiny door open. The room was dark, but he felt a tingle of energy. ⏎  ⏎ The door creaked open, and a door opened. Inside was a room filled with old letters and letters
- **b5_control** (d2 0.95, rep4 0.00): The robot opened a door to another world. "I can help you," the girl said with a smile. The fairy nodded, and they both felt a bond form. ⏎  ⏎ They decided to test it. They decided to find the treasure and helped others. They gathered the to
- **b5_fast** (d2 0.93, rep4 0.00): The robot opened with a message. ⏎  ⏎ In the minds of the past, the robot had to leave. The man was scared. They had to leave, but the robot was safe. The robots were scared, and their eyes grew strong. The leader felt a chill.
- **b5_fast_copy** (d2 0.88, rep4 0.00): The robot opened the door. It was a place that it could be a place where it could be? ⏎  ⏎ Mia and Kim was afraid. She had heard of a hidden treasure in a dark cave. She had heard tales of a lost city where the people had been. She felt a pull to find
- **b5_split** (d2 0.92, rep4 0.00): The robot opened to see the world. ⏎  ⏎ The aliens were amazed, and they saw the robot's factor. They were not just a robot; they were a robot, a superhero. The robots looked at with big eyes and glances. They were f
- **b5_split+copy** (d2 0.95, rep4 0.00): The robot opened up to a piece of paper. "I'm sure," it said. ⏎  ⏎ With a flash, the robot's eyes lit up with joy. "You are a true hero!" it said. The robot looked at the robot and said, "I am a hero
- **b6_max** (d2 0.93, rep4 0.00): The robot opened its door. The door opened, and a pedestal. It was not just a red but a piece of paper. It was a small box. It had a map! The map had a map, said to open the treasure. ⏎  ⏎ With a deep breath, the

### Prompt 5

- **baseline_flagship_e27** (d2 1.00, rep4 0.00): A spaceship landed on the shore. It had a big red X on it. He felt a spark of excitement and decided to follow it. ⏎  ⏎ As he walked, he met a girl named Kim. She looked sad and lonely. "What's wrong?" he asked gently.
- **baseline_moe8_3k (6-blk MT4)** (d2 1.00, rep4 0.00): A spaceship landed softly on the ground. A girl named Kim, who loved to dream big. One day, she found a shiny stone. It sparkled like the sun. "What is this?" she wondered. She picked it up and felt a pull in her heart. ⏎  ⏎ As she touched the stone
- **b5_control** (d2 1.00, rep4 0.00): A spaceship landed in a small village. This world was filled with flowers and laughter. But then, she noticed a group of people. They were having fun and silly songs. One day, a big storm came, and the best. The girl felt a sense of p
- **b5_fast** (d2 0.92, rep4 0.00): A spaceship landed in the sky. The castle was a piece of paper. The crew was excited and scared. The crew cheered, and they felt a rush of hope. ⏎  ⏎ They ran to the ship and pushed it. The crew was scared,
- **b5_fast_copy** (d2 0.70, rep4 0.17): A spaceship landed in the sky. Dust filled the air, and the air was cool. The people were bright and full of life. They danced in the center of the city, and the air was cool. The people were happy, and the air was cool. ⏎  ⏎ As they mo
- **b5_split** (d2 0.94, rep4 0.00): A spaceship landed with a big smile. ⏎  ⏎ They soonared for the first time. They laughed and danced under the stars, and soon they were flying. They were flying high and climbed aboard. They flew high above the clouds, loo
- **b5_split+copy** (d2 1.00, rep4 0.00): A spaceship landed Gold. Ones, but they were not afraid. It was a place of dreams and dreams. The boy felt a spark of excitement. He wanted to find out if the starfish would come. ⏎  ⏎ As he walked, he saw a big rocket made of
- **b6_max** (d2 0.97, rep4 0.00): A spaceship landed. An alien stood in the center, its eyes filled with music. "You have to find the lost city," it said. "It's not just about treasure, but what we need to find it." ⏎  ⏎ They searched the cave, and the ground shook.

### Prompt 6

- **baseline_flagship_e27** (d2 0.98, rep4 0.00, hits []): Captain Zara boarded the silver starship Nova. She loved to explore the stars, but she felt a warmth in her heart. She wanted to see the world beyond her small, and she could see herself. With a deep breath, she closed her eyes. ⏎  ⏎ As she walked, the world around her shimmered. There were glow
- **baseline_moe8_3k (6-blk MT4)** (d2 0.98, rep4 0.00, hits []): Captain Zara boarded the silver starship Nova. She dreamed of flying to the stars. But one day, the stars twinkled brightly, and they began to dance. The boy felt a spark of hope. He decided to share his story with his father. ⏎  ⏎ As he read, the book spoke of his dreams. He told stories of a
- **b5_control** (d2 1.00, rep4 0.00, hits []): Captain Zara boarded the silver starship Nova. She wanted to find the treasure, but it was not the end of the day. ⏎  ⏎ With a deep breath, she decided to follow the map. She walked through the forest, feeling the cool breeze. The trees whispered secrets, and she felt a pull towards the dark
- **b5_fast** (d2 0.95, rep4 0.00, hits []): Captain Zara boarded the silver starship Nova. She had heard of a secret society that had once been filled with love, and they were. ⏎  ⏎ In the quiet of the mission town, a girl named Mia, who was known for her lost dreams. She had heard stories of a lost city called G
- **b5_fast_copy** (d2 1.00, rep4 0.00, hits []): Captain Zara boarded the silver starship Nova. She had heard of a treasure hidden in the mountain, a place of dreams. She wanted to find it, but the silence was not afraid. ⏎  ⏎ As she walked, the air grew colder, and the walls were thick with dust. She pus
- **b5_split** (d2 0.98, rep4 0.00, hits []): Captain Zara boarded the silver starship Nova. She was a brave knight, and she was ready to face anything. ⏎  ⏎ Stars twinkled in the sky as a girl named Kim found a shiny key. It sparkled in the sun, and it looked like a star. She picked it up and felt a warm bree
- **b5_split+copy** (d2 0.93, rep4 0.00, hits []): Captain Zara boarded the silver starship Nova. She had to find a hidden treasure in the waves. ⏎  ⏎ As she entered the waves, she found a small boat. It was dusty but beautiful. She picked it up and felt a pull, a rush of energy. The boat was dusty but
- **b6_max** (d2 1.00, rep4 0.00, hits []): Captain Zara boarded the silver starship Nova. She was a captain of the stars. It was said to be a place where people lived there. They were dangerous and wildly. ⏎  ⏎ One day, a girl named Mia found a map in her backyard. "What is this?" she asked. The map showed a

### Prompt 7

- **baseline_flagship_e27** (d2 1.00, rep4 0.00, hits []): Dr. Kai found a glowing blue crystal on Mars. When he touched it, he felt a rush of excitement. The door opened, and a small alien with big eyes. ⏎  ⏎ The alien looked at the map and said, "I am a magical place. I can take you to a world of dreams!" The girl's eyes wid
- **baseline_moe8_3k (6-blk MT4)** (d2 0.96, rep4 0.00, hits []): Dr. Kai found a glowing blue crystal on Mars. When the sun was high, it was a place of joy and laughter. ⏎  ⏎ As the sun set, the boy knew it was time to go home. He promised to return to the island, where dreams could come true. ⏎  ⏎ Brightly, a young boy named Leo walked through the
- **b5_control** (d2 1.00, rep4 0.00, hits []): Dr. Kai found a glowing blue crystal on Mars. When she opened it, she saw a small door! The door opened, and inside was a room full of colorful flowers. ⏎  ⏎ Inside, the lights sparkled with light. The girl felt a warmth in her heart. She knew that the magic of the sea was special. It was not just
- **b5_fast** (d2 0.93, rep4 0.00, hits []): Dr. Kai found a glowing blue crystal on Mars. When I faceed without it, I felt a pull to find it. If I find it, I could find it, the star shining brightly. ⏎  ⏎ Int I was a star that glowed in my hands. I touched it, and the light shone brighter. I
- **b5_fast_copy** (d2 0.94, rep4 0.00, hits ['crystal']): Dr. Kai found a glowing blue crystal on Mars. When it was just a game, but it was a game, a group of kids gathered. They had a special crystal that could bring happiness to everyone. ⏎  ⏎ As they played, the kids shared the festival. They
- **b5_split** (d2 0.93, rep4 0.00, hits ['crystal']): Dr. Kai found a glowing blue crystal on Mars. When the crystal was the festival of Lost Circle, a gentle breeze appeared, and the ground shook. The ground shook, and a loud noise echoed. A figure appeared, a
- **b5_split+copy** (d2 0.90, rep4 0.02, hits []): Dr. Kai found a glowing blue crystal on Mars. When it was time to go, the aliens cheered. They all cheered and danced with joy. ⏎  ⏎ As they shared their stories, the boy realized that the magic of the city was not just a place but the joy they shared. They promised to always share their stories, and they promised to always rememb
- **b6_max** (d2 0.92, rep4 0.00, hits []): Dr. Kai found a glowing blue crystal on Mars. When it was time to leave, the crystals sparkled like stars in the night sky. ⏎  ⏎ In this land, the mother and the mother shared her story. They shared stories of the past, of the missing crystals. The mother felt a conne

### Prompt 8

- **baseline_flagship_e27** (d2 0.93, rep4 0.00, hits []): The android unit Seven warned Commander Rex about the stars. It was hidden in a cave far away, but it was also a place of joy and friendship. ⏎  ⏎ Anne sat on a hill, staring at the stars. They twinkled like diamonds, dreaming of the stars. "What if I could
- **baseline_moe8_3k (6-blk MT4)** (d2 0.97, rep4 0.00, hits []): The android unit Seven warned Commander Rex about Dreams, but they are not the only one. The crew gathered around, but the prince felt a deep connection. ⏎  ⏎ As they walked deeper, shadows danced around him. He felt a chill run down his spine, but he was alone
- **b5_control** (d2 0.95, rep4 0.00, hits []): The android unit Seven warned Commander Rex about the sea. They were not just a piece of the past, but today, they could be a hero. ⏎  ⏎ As they walked, they found a group of friends. They found a hidden cave filled with gold coins and shiny jewels. The
- **b5_fast** (d2 0.76, rep4 0.06, hits []): The android unit Seven warned Commander Rex about the castle, but the Golden Circle. The kingdom was known for its power, and the people were scared. ⏎  ⏎ In the end, the people were scared. The people were scared, but the villains were scared. They
- **b5_fast_copy** (d2 1.00, rep4 0.00, hits []): The android unit Seven warned Commander Rex about the magical lands, but it was a good idea. ⏎  ⏎ As the sun began to set, they sat in silence. The boy felt a sense of peace wash over him. He had heard tales of a lost city that could never be before. "
- **b5_split** (d2 0.91, rep4 0.00, hits []): The android unit Seven warned Commander Rex about the Shielder. ⏎  ⏎ With the crystal in hand, the crystal glowed with light. The lights flickered, and the room filled with light. People came from a figure, and the ground shook. The air was thick
- **b5_split+copy** (d2 0.94, rep4 0.00, hits []): The android unit Seven warned Commander Rex about the city'sions. It was said to be hidden in the darkness, but it was dusty and dangerous. ⏎  ⏎ As they walked, the air smelled sweet. "It's a secret place," the figure said. The air was thick
- **b6_max** (d2 1.00, rep4 0.00, hits []): The android unit Seven warned Commander Rex about the truths, and the magic of the past. ⏎  ⏎ Among the tall trees, a woman named Kim sat in her room. She was known for her secrets, a place where everyone lived there. One day, she found a tiny door in a tree.

## 4. Key findings

1. **Dropping block 6 costs +0.050 val_ce** (b5_control 2.1769 vs 2.1272) and slightly worse recall. That is
   the price the memory must buy back to justify the −2.07 s/tok saving at E=27.
2. **`b5_split` buys it back roughly twice: 5 blocks beat the 6-block baseline.** val_ce 2.0823 (−0.045 vs moe8,
   −0.095 vs control), rec16 **3.710** (beats the 24.3M flagship's 4.164 at E=8), rec64 4.095. Generation
   diversity stays healthy (d2 0.867, rep4 0). Modeled at **9.82 s/tok at E=27 (−0.80 s vs production)**.
3. **`b5_fast` (token-KV + direct reads) is the cheap version but recovers only about half the block-6 loss**
   (+0.022 vs moe8). It still gives a big rec16 gain (3.976). Its pos0-31 CE (2.595) and fresh_ce are worse
   than control, and it has the lowest d2 among the non-copy runs (prompt 8 falls into a "the people were
   scared" loop). Its distinguishing advantage is prefill: 15-token prompt in 11.1 s versus 70.6 s for split.
4. **The copy pointer is no longer close to additive.** On top of split-head Hopfield it adds only −0.007 val_ce
   and −0.125 rec16 (rec64 slightly worse). On b5_fast it adds −0.006 / −0.20 rec16 but drops diversity
   (d2 0.775, rep4 0.037; prompt 5 loops "the air was cool"). The content heads already cover most of what the
   pointer did on dense d192, where superposition was 94%. Its cost is +0.16 s/tok, +1.2 KB WRAM and a
   full-forward prefill.
5. **`b6_max` is the IQ leader: val_ce 2.0364 (−0.091 vs moe8), rec16 3.251, rec64 3.689.** At E=8 it beats
   the E=27 flagship on long-range recall by 0.91 / 0.35 nats, though it still trails on val_ce by 0.125. The
   gain over b5_split mixes the 6th block with L128, so the two effects can't be separated. At E=27 it is
   **slower than production** (12.34 s/tok, 1 head tile, 512/512 banks). The DMG-friendly targets are E=26
   (12.08 s, 2 tiles) and E=16 (10.98 s, 422 banks, 6 tiles).
6. Entity retention on prompts 6–8 is still ~0 everywhere (best 1/7 for b5_split and b5_fast_copy, both "crystal").
   Recall-CE gains have not yet shown up as story-level name reuse at 64 tokens, T 0.6.
7. Qualitatively, `b6_max` gives the most "sci-fi" continuations ("A spaceship landed. An alien stood in the
   center… 'You have to find the lost city,' it said."), and `b5_split` keeps the crystal thread on prompt 7.
   The 3k-step models still drift into fantasy and treasure tropes, and the effect is small next to the noise
   from one seed.

## 5. Wave 3B scale-up recommendation

- **Champion-Fast (5-block): `b5_split`** (ext decay + projected dual-read split 2+2, L64 @ blocks 2 & 4, no copy
  pointer). Scale to **E=27 (9.82 s/tok, 508 banks)** and **E=26 (9.82 s, 497 banks)**. It is the only 5-block design
  that beats the 6-block baseline (by 0.045 nats) while saving ~0.8 s/tok, and it has the best diversity among memory runs.
  At E=16 it costs +0.26 s/tok versus E16 production, so E=16 is a quality bet, not a speed win.
  - Caveat: ~70 s prefill for a 15-token prompt. If interactive time-to-first-token is a hard constraint, scale
    **`b5_fast`** as a backup (8.75 s/tok at E=27 and an 11 s prompt). It still trails the 6-block baseline by +0.022.
  - Leave the copy pointer out of both champions: its marginal gain is ≤0.007 nats and it costs extra prefill and WRAM.
- **Champion-MaxIQ (6-block): `b6_max`** (ext decay + projected dual-read split 2+2 L128 @ blocks 2 & 4). Scale to
  **E=26 (12.08 s, 510 banks, 2 tiles)** and **E=16 (10.98 s, 422 banks)**. Skip E=27: it gains one expert at the cost
  of one head tile (+0.26 s) and leaves no free banks.
  The copy pointer is excluded here because it overflows WRAM.
- Suggested cheap ablation before or alongside 3B: `b5_split128` (`--run b5_split128`). It separates the L128 effect
  from the 6th block. Modeled at 10.01 s/tok at E=27 (508 banks, 6 tiles, 1,464 B WRAM), still under production, so it could deliver most of b6_max's recall gain at 5-block speed.
- Every result here comes from a single seed at 3k steps. Re-check the top two with seed 1 before committing
  flagship-scale compute.
