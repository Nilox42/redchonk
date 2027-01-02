# How RedChonk works

## The problem

The model has 14,336 experts of 3.2 MiB (28 layers with 512 each; every token uses 10 per layer): 45 GiB. The PC has two cards of 24 GiB, but only one is fast
to reach: the main card has 16 PCIe lanes (14 GB/s), the helper hangs behind the chipset (1.6 GB/s each way). The processor is old (6 cores, AVX2) and takes 0.3 ms for
one expert. Two conversations of 400K tokens need 8 GiB of the main card for their context: 10 KiB per token, half precision, in the 8 of 40 layers
that look back at every token; the others keep a state of 30 MiB, however long the conversation is.

## Who does what

| | holds | does |
| --- | --- | --- |
| Main card | all other weights, the draft model, both contexts, copies of about 5,520 experts (4,300 beside two contexts of 200K) | everything but the experts of others |
| Helper card | 7,486 experts, the busiest, and nothing else | calculates them where they are |
| RAM | the other 6,850 experts | home of what the main card has copies of |
| Processor | | the 0.1 to 1% of expert calls that neither card has |

Weights never cross the slow link. Only a layer's inputs and the sums of its outputs do: 3 KB each way per token.

The busiest experts are chosen from what past conversations used (`redchonk.eprof`, written while running and at the end, read at the start). Which experts the main card has
copies of changes all the time: up to 8 at once give way to busier ones, without anybody waiting.

## Writing

A pass takes up to 8 tokens through the model, of both conversations together: they share every read of the weights, which is why two chats write more in all than one.
If three write, each pass takes the two that have waited longest.
For each layer with experts the main card

1. chooses the experts and mails their numbers and inputs to RAM, before it does anything else in the layer,
2. calculates its own share together with the rest of the layer,
3. waits for the helper's and the processor's sums, if there are any.

The helper's part of the pass is queued in advance and starts when the mail arrives. No thread stands between the cards.

Everything from one layer's mixer to the next one's (the experts' sum, the common expert, the streams, the choice of experts, the next mixer's projection) is one launch,
`d_between`. Its groups of threads wait for each other on counters in VRAM instead of the whole card becoming empty between two kernels, and while they wait their first weights are
already on the way. That is safe because the card starts groups in their order, so whoever is waited for has begun; and every wait has a limit.

At the end the last hidden states are multiplied with one matrix of 262,144 rows, which took the main card a millisecond. Since 0.8.0 the helper, which has nothing to do then, calculates 30 of 64 parts of
them (`words.rs`). Its link is too slow for a megabyte of scores per token. So each card keeps its scores, they tell each other their highest one, and the helper sends the sums of its parts and the tokens that
may be drawn at all: those that reach `min_p`, or its best 2,048 if there are more. The main card draws from both lists. The drawn tokens are the same bit for bit, whoever has which rows. While the other chat reads a
prompt the helper has its experts to calculate, and the main card does all rows alone; so it keeps the whole matrix, which the draft model needs there anyway.

Each conversation adds guesses to its newest token: from the draft model (DFlash2, up to 7 tokens), or from earlier text if that has been right more
than 80% of the time lately. How many of whose guesses go along is decided by what they are likely to bring per millisecond; both the chances and the milliseconds are measured
while running. Every token of a pass
leaves its recurrent state in a ring of 9, so going back to the last right one costs nothing.

The draft model is Red Hat's DFlash2 for this model: three layers that see what goes into five late blocks of the big model (33, 34, 35, 37, 38) for the last 2,048 tokens, and guess 7 tokens at once from
the newest one. Its weights take 4 bits. It does not look at all 262,144 tokens but at a list that begins with the first 65,536 and grows by what the conversations use. A token that is missing cannot be
guessed, that is all: the big model always draws from the whole vocabulary.

Whether a guess counts is decided in one of two ways:

- **With a seed in the request, at temperature 0, or without top-p and top-k**: a guess counts if it is the very token the model draws at that place. So guesses never change the text.
- **Else by rejection sampling** (since 0.7.0). The guess is drawn from the draft model's chances q and counts with the chance p / q, at most 1, where p are the big model's. If it does not, the token is drawn
  from what p has more than q. Every token then comes exactly as often as without a draft model, and more guesses count, but the text also depends on what was guessed.

The engine may also take the likeliest token there without drawing: that is a guess drawn with the chance 1. The card reports for every place how likely either kind was to count, and the engine takes the kind
that has counted more often where the draft model was as sure as here. That turned out to be no better than always drawing (numbers under 0.7.0).

The second way has a trap: whether a guess goes along must be decided before it is drawn, from the chances at its place and the guesses before it. Whoever looks at the guess itself, or at what the draft model
expects after it, makes those tokens more frequent that look good. So the guesses are judged in turn (`share` in `guess.rs`), and later ones are assumed to be as likely as the one in question. Three tests
watch over it: 600,000 short texts of a model of six words, where the wrong way must be noticed; 32,000 draws on the card against the exact chances (`check`); and `fair` in `lab`, which writes the beginnings of
answers with the real model both ways and compares how often each came.

No thread of the processor spins for long: the experts' threads sleep after a millisecond without a job, the one that waits for the cards sleeps through the first 60% of a pass. The
sleep that the processor offers user programs (MWAITX) would save a little more, but AMD's erratum 1109 says that a thread may hang in it.

## Multiplying

Nearly all of a pass is matrices of 8-bit numbers times 1 to 8 vectors, and nearly all of that is reading the matrices from VRAM (900 GB/s). What counts there:

- **Order in memory.** The matrices lie in tiles of 32 rows x 128 columns, 4 KiB, a cache line per row. The memory has 24 channels that take turns every 256 bytes: from tile to tile the
  rows are moved on by two places, and the groups begin with different rows, so that threads that run at the same time ask different channels. For a pass over one token that
  made 143 us of 152 for a `d_between`.
- **No place in the cache.** A pass reads 4.6 GB of weights once each. They are fetched past the card's 96 MB cache (nontemporal loads), where they only pushed out what is used again.
- **Up to four tokens**: every thread has 32 columns of a row and the vectors' numbers in its registers. Many small groups keep the memory busy.
- **From five tokens on** the arithmetic is the limit. Every thread has a whole row, so the vectors' numbers are the same for all 32 threads of a wave and come from scalar registers. The card can do two
  multiply-adds in one instruction if what they need lies in different banks of registers (number mod 4). The compiler does not look at banks; `tools/block.py` writes
  this part and gives every number its place.
- Whatever the number of tokens, the additions have the same order, so a token's result has the same bits in every pass.
- A launch must not write a vector that it has read before: the threads with whole rows read through the scalar cache, and nothing renews that within a launch.

## Reading

A prompt goes through in chunks of 2,048 tokens. In every layer the main card calculates the experts it has, the helper its own, the processor a few rare ones, and the rest are
streamed from RAM through a staging area.

The big matrices of a chunk are multiplied while the next columns are already on their way from memory (`gemm_ahead`, from Pyroclast 0.7).

Two chunks are on their way at once, each in a lane with memory of its own: while the helper and the slow link have the experts of one, the main card goes on with the other. For a layer of a
chunk 3.1 MB go to the helper, in 2.15 ms, and 6.3 MB come back, in 3.9 ms.

While another conversation writes, only one lane is used and the two take turns: one layer with experts of the prompt, one pass of the writer. If both read, they take turns chunk by chunk.

**Experts on their way from RAM** (since 0.13.0). The program checks every expert before it goes to the card. It used to add up its checksum and then copy it into the page-locked buffer that the card reads, all on one thread. Now both happen in
one go, word by word and past the cache (`copy_summed` in `store.rs`), and two threads share a list of more than 8 (`Ferry::copy_all`). An expert that was damaged is found afterwards, and copied again once it is repaired.
On this PC that part alone took 624 us per expert before, and then 289 with one thread, 211 with two and 196 with three.

**Long chunks** (since 0.13.0, only with one card). There most of the time goes into bringing experts from RAM, and a chunk of eight times as many tokens needs far less than eight times as many of them. So a long prompt that is alone is
read in chunks of up to 16,384 tokens. Their parts of 2,048 go through the mixers one after the other, each from the state that the one before has left; only the experts are calculated for the whole chunk, each brought once (`Room`, `Span` in
`main_card.rs`). The memory for it, 642 places of experts, is lent by the experts as long as the prompt is read, as for pictures. The last 4,160 tokens and more go in chunks of 2,048 as always: the draft model looks at them, and there are
states to go back to. The result has the same bits. A conversation that begins in the middle of a long chunk has to wait for its end. With two cards, which hold nearly all experts, there are no long chunks.

### Searching a long context

In 8 of the 40 layers every token looks at the 2,048 earlier tokens that score best with it. For the 2,048 tokens of a chunk at 390,000 that is 800 million scores per layer. Up to 0.3.1 all of
them were written to memory and read five times to find the best. Beyond 32,768 tokens it now goes like this, for 128 tokens at a time:

1. `p_scan_some` calculates the scores of 16 positions in every 256, and `p_scan_from` reads off them from where on a score may be among the best: it aims at 3,072 instead of 2,048.
2. `p_scan_all` calculates all scores and keeps only those above that, with their positions. Eight waves share the queries in the group's memory; before, each wave fetched them through the
   caches again for every 16 positions, and that took longer than the maths.
3. `p_scan_pick` finds the best among the few thousand that are left.
4. If fewer than 2,048 or more than 6,144 were kept, or equal scores make the choice unclear, the token gets all its scores after all (`p_scan_again`, `p_scan_row`). About one token in 2,000
   needs that. With every token forced to, a text of 8,192 tokens behind 195,000 took 13 to 16% longer.

The sample only decides what is kept, never what is chosen: the list is the same as before, and so is every bit of the model's state and scores (compared at 0, 30,000, 195,000 and 390,000 tokens; up
to 195,000 also with the fourth step forced for a third of the tokens and for all).

Microseconds of the main card per chunk, 272 W, with the timeline on, which adds about 6 to every launch:

| | before, 195,000 | now | before, 390,000 | now |
| --- | --- | --- | --- | --- |
| Scoring | 77,000 | 59,200 | 163,500 | 116,900 |
| Picking | 59,200 | 19,300 | 187,000 | 24,500 |

Two more things were tried. 32 instead of 16 positions per wave halve the reads of the queries and gained 0% at 195,000 and 1.3% at 390,000, so the matrix units themselves seem to be the
limit: left out.

While writing, eight launches found the best until 0.7.1; one group per token that read all scores itself was slower (10.5 instead of 10.1 ms for a pass of one token at 390,000). Since 0.8.0 the launch that
calculates the scores also notes the largest of every 16. At least 2,048 scores are as large as the 2,048th largest of those, so one group per token looks at them first and then reads only the lines that can
hold one of the best (`best_row` in `sample.h`). The scores themselves need fewer additions, because four keys share the sums over the lanes (`idx_scores`).

## Pictures

The picture reader has 30 layers and 3.4 GB of weights. They stay in RAM, with a checksum for every 2 MiB, and are not page-locked. For each picture three threads of low
priority carry them to the main card, two layers at a time, checked on the way. The card does all the maths, so the processor has only the copying to do.

- `python3` with Pillow opens the file, in a process that is started before the engine takes its memory. (Starting one later stopped both chats for 120 ms each time.)
- A picture becomes one token per 28 x 28 pixels, at most 3,079. Before the chunk with these tokens is read, the reader works out what stands there instead of embeddings.
- While the other conversation writes or reads, the reader takes turns with it: pieces of about 12 ms.
- It needs up to 1.2 GiB for the moment. They lie in the middle of the experts, where neither context can ever get; the experts there leave and come back later.
- The result is kept in RAM (up to 1 GiB for all pictures), so further questions do not read the picture again.

## Memory of the main card

    [ second chat's context -> | experts, for the moment a picture, experts | <- first chat's context ]

That is how up to two chats lie: the kernels calculate where a block is. A third one has no end of its own, so with `--slots 3` the arena is cut into blocks, every chat takes the
lowest free one when it needs one, and a table on the card says where each is:

    [ blocks of all chats, in the order in which they were needed -> | experts | (a picture) experts ]

Contexts grow in blocks of 4,096 tokens (40 MiB), and the experts in the way leave. A conversation that must make room for another is copied to RAM (`--park`), one
block per step so that the other chat does not notice, and comes back the same way. Every 2 MiB of it get a checksum before they lie in RAM. A block that has changed there is
not used: the conversation goes on from its newest mark before it, and the rest is read again.

A conversation can only go on from a place whose recurrent state (31.6 MB) was kept: a mark. There is one at the end of every prompt, one where the first question begins (behind system prompt and tools, from 1,024 tokens
on), and one where a prompt leaves a conversation that is known, if more than 1,024 tokens follow. Since 0.12.0 the last two chunks that end at least 64 tokens before a prompt's end get one, too, if it saves at least
4,096 tokens: another question behind the same files is another conversation from its first different word on, and up to 0.11.1 it read all of them again. Now it reads the last 64 to 2,111 tokens of the files and the
question, or one chunk more if the questions differ that early. It gets a place of its own: the conversation before it stays as it is, and two chats about the same files do not push each other out. These marks stay in RAM,
the SSD does not get them. The idea is Pyroclast's.

## Conversations on the SSD

What was on the card or in RAM is gone when the PC is off, and 328,000 tokens took 81 s to read again. So conversations of 8,192 tokens and more also go to a folder on the SSD (`--disk`):
when they have to leave the card, when nobody has asked them anything for two minutes, and all that is left when the server ends.

A client sends an answer back a little different from how the model wrote it (other spaces in a tool call's arguments), and the tokenizer would cut some of its words into other pieces. So the server remembers the tokens
of every answer by what it says (`Memory` in `prompt.rs`). Up to 0.7.1 it forgot them when it ended: the first question to an old chat then found only the part before the first such difference, and the rest was read
again, in real use 150,567 tokens in 26 s and 341,193 in 72 s (2027-01-01). Since then it learns them again at the start from the conversations on the SSD: 1,348 answers of 10 conversations in 0.1 s. It keeps 10,000
answers instead of 1,000, and forgets those first that were not needed for the longest time.

### Thoughts that a program leaves out

Mistral says to send the model's thoughts back with every answer, and that without them its answers get worse. Others have reported that it stops thinking after some tool calls without them, and then
calls the same tools again and again. Many programs leave them out all the same. So since 0.10.2 the server puts them back (`Memory::find`), if it wrote the answer itself and knows for certain which one it is:

- by the ids of its tool calls, which are never given twice, or, where a program makes its own ids and where there are none,
- by its place: everything that was said in the chat before it has to be the same (`Trail`). Thoughts, tools and settings do not count there, as they may change. After a restart the server learns this from the
  conversations on the SSD, too.

Text and calls must be unchanged in both cases. The chat is then token for token the one that the model wrote, so nothing of it has to be read again. If it would be too long with the thoughts, it is taken as it
came. `"preserve_thinking": false` in a request, also within `chat_template_kwargs`, or `--thoughts as-sent` for the whole server leave everything as it came. There is a reason to want that: in chats of 300,000 tokens and more some have seen
the model repeat old thoughts word for word, which ended when they were gone.

Checked with the 31 real conversations on the SSD of the PC above (2027-01-01, `stored_chats_are_known_again`): of 2,257 answers, 1,937 had thoughts. Looked for without them, all 1,937 were found with the right ones. With the model itself (0.10.2, two cards, temperature 0) two short chats, one of them with a tool call, had 143 and 215 tokens with their thoughts,
whether the program sent them or the server put them back, and 1 token was read of each; the first had 58 without them. The speed of writing did not change.

If a program demands a tool call (`tool_choice`), the server begins it, and the model writes on from there. Up to 0.11.1 it could begin a thought in the middle of it, which at `"reasoning_effort": "max"` it did, and the call was
lost. Since 0.12.0 the mark that begins a thought cannot be drawn there. With `"required"` the model may still think aloud before the name of a tool, as ordinary text, and close that like a thought: the program gets it as
a thought, and then nothing but the call can follow. Before that it could go on with an ordinary answer, and there was no call.

Since 0.13.0 a streamed tool call arrives in parts: first its name, with the first of its arguments, then the arguments as the model writes them (`Begin` and `More` in `prompt.rs`; the same in Pyroclast, where the idea comes from). Before that a
program saw nothing until the call was complete, however long the file was that the model wrote into it. Only white space waits until something follows, because around the arguments it is left out. What the server remembers of an
answer is still the complete call (`Call`). If an answer is cut off in the middle of a call (`max_tokens`), a program that streams has its first part and `"finish_reason": "length"`, or an item of the status `incomplete` in the
Responses API; whoever asked for the whole answer gets no half call.

Thoughts are read under all names that are in use: `reasoning_content`, `reasoning`, `thinking`, `reasoning_details`, `thinking_blocks`, parts of the type `thinking` or `reasoning` with a text or a list of
texts, and `<think>` at the beginning of the text. Up to 0.10.1 the list, which is Mistral's own form, arrived as an empty thought, and the dashboard's chat left the thoughts out.

- **Only what is new.** A block of context never changes once it is full. Each block, and each state to go back to, is a file named after its checksum: what is there already is not
  written again, and conversations with the same beginning share it. A turn of a long chat costs 100 to 200 MB, not 3 GB.
- **Whole or not there.** The small file that names a conversation's parts is written last, after everything else is safely on the drive. What a freeze leaves behind counts as nothing
  and is deleted at the next start. So is everything that belongs to another model file or another `LAYOUT`.
- **Nothing is believed.** The checksums are those from before the bytes ever lay in RAM. They are compared before writing, after reading (a second time in other memory if they
  differ) and before the card gets them. If a part is damaged or missing, the conversation goes on from its newest mark before it, and the rest is read again.
- **Nobody waits.** Three threads read ahead while the card takes one block per step, so another chat goes on writing. In the background at most 100 MB/s are written, and nothing while
  the drive is within 12 degrees of its own warning (at most 15 minutes per part, and only if Linux shows its temperature). At the end of the server it goes as fast as the drive can. Up to 0.8.1 it was written at full speed
  with pauses of the same length: 1.7 GB in 3 s, and one such minute came right before the SSD of the PC this was written on refused to write.
- Up to 60 GiB (`--disk-size`), and 20 GiB of the drive always stay free. Who was not asked for the longest goes first. A copy that has less than 4,096 tokens (or a sixteenth) that a newer one does not
  have is replaced by it: a chat whose program leaves the thoughts out changed with every question up to 0.10.1, and would have left a copy behind each time.

Measured (2026-12-31, version 0.5.0, `tools/ssd_test.py`, each once; the time until the prompt is read, with the few tokens that were new):

| | read again | back from the SSD |
| --- | --- | --- |
| 145,000 tokens, while another chat writes | | 2.65 s; the other chat waited 34 ms at most, 18 ms otherwise |
| 145,000 tokens, alone, from what was saved before a "freeze" (a copy of the folder) | 27.3 s | 2.18 s |
| 53,000 tokens | 9.4 s | 1.65 s |

`check` saves 3,000 and 20,000 tokens and goes on with the same bits. The end of the server in the middle of an answer, with 0.4 GiB still to be written, took 4.0 s, of which 1.5 s were for saving. The drive
alone gives 1.1 GB/s to one reader and 1.8 to 1.9 GB/s to two or four (files read directly, 2 MiB at a time). Writing speed is as before: 238, 225 and 324 tok/s for short questions, long files and two chats.

### Two or three at once

Measured on 2026-12-31 with version 0.6.0's kernels, the main card at 272 W, the same questions for all: answers of up to 700 tokens at temperature 0.7, "files" behind about 50,000 tokens. Tokens per second
of each chat (these servers did not have the last change to the loops yet, see below):

| | one, short | one, files | two, short | two, files | three, short | three, files |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5.0, 2 chats of 409,600 | 232 | 216 | 193 | 177 | | |
| 2 chats of 409,600, at the two ends | 231 | 215 | 192 | 171 | | |
| 2 chats of 409,600, in blocks (`REDCHONK_BLOCKS=1`) | 231 | 206 | 192 | 170 | | |
| 3 chats of 270,336, in blocks | 229 | 231 | 192 | 166 | 138 | 115 |

A pass took 10.9 to 11.0, 11.9 to 12.0, 12.7 to 12.8 and 13.5 to 13.9 ms in all four: the rest of the differences is luck with the guesses. In all, three short answers at once came at 340 tok/s, two at 329. So a third
slot brings hardly any speed, but its chat need not wait. While two chats wrote and a third one read 8,495 tokens, none stood still.

With two chats nothing got slower: passes of 1 and 4 tokens within 0.4% and reading within 0.1% of 0.5.0's kernels, at 0, 100,000 and 390,000 tokens, with the same bits. At first reading was 0.5 to 1.1% slower,
because every step of the loops over earlier tokens asked which of the two ways the context lies; now those loops are there twice. Reading in blocks was 4 to 10% faster in one run and 2% faster to 2% slower in the next,
with other experts on the main card each time: which of it comes from the blocks was not found out.

A chat that begins like another one copies that one's blocks. Up to 0.5.0 it did not notice if the other chat got a new conversation meanwhile, and could go on with what was never said in its own (found by
reading the code, seen nowhere). Now each block's tokens are compared before it is copied; `check` makes it happen.

## When something goes wrong

- Every wait has a limit. If a card or a thread does not answer in 1.5 s, whoever waited says so, and the pass is run once more from the state before it. If that fails too, the
  answers end with an error; after repeated failures the engine refuses work instead of guessing.
- If that happens while another chat reads, the wait may have been one of its chunk's, and its sums are wrong then. So chunks on their way count as nothing, and their tokens are read again. (Up to 0.3.2 the
  chunk went on with whatever it had: found by reading the code, seen nowhere in 2,258 answers of the log. `fault` in `lab` makes it happen: without the repair the chat's state was another one, with it every
  bit is the same as without the fault.)
- A program that connects and then says nothing, or sends its request a byte at a time, holds one of the 64 connections. Up to 0.12.0 it could do so for 120 s with every byte, and 64 of them kept everybody else out.
  Since 0.13.0 a request has 30 s to arrive, and when all places are taken, the connection that has been silent for the longest time makes room (`Shared::make_room`). Whether somebody may ask at all is decided before the body
  is read: up to 256 MB of it would lie in RAM, which the experts need.
- Every expert has a checksum, taken while it is loaded, and so has every piece of the picture reader. Those in RAM are checked after loading, before each copy to the main card, and round and round in the background.
  A changed one is read from the model file again and gets another page of RAM; the bad page stays locked away until the engine ends.
  This is not theory: the PC this was written on has a memory cell that loses a bit, and without the check it would sit in some expert.

## Is it right?

Compared with Pyroclast 0.5.10, from which the maths comes (KL divergence of the scores over the whole vocabulary):

| | mean KL | same best token |
| --- | --- | --- |
| 300 tokens one by one from the start | 8e-10 | 300 of 300 |
| 40 tokens after a prompt of 100,000 | 6e-4 | 38 of 40 |
| for comparison: Pyroclast's own two paths at that place | 3e-3 | 38 of 40 |

`redchonk check` finds the same bits for 1 to 8 tokens per pass, alone or beside another chat, in either chat's memory, set aside in RAM and back, up to 390,000 tokens.
There, 8 tokens read as a prompt instead of written differ by a KL of 1.4e-7 on average. Ten values hidden in 328,652 tokens of source code were all found.
With fixed seeds `redchonk same` finds the same text with and without guesses and beside one or two other chats, at temperatures 0, 0.7 and 1.

Pictures, also compared with Pyroclast 0.5.10:

| | |
| --- | --- |
| the picture as numbers, before the reader | identical (4 pictures) |
| what the reader makes of it, 431 to 3,079 tokens | mean difference 1e-6 to 2e-5 at typical values of 0.06 |
| scores of 185 tokens after a picture of 1,835 tokens | mean KL 1.5e-3; Pyroclast's own two paths: 8e-4 |
| "Which number is in the picture?", 72 pictures | the same answer to 70; the other two were misread by both |

In that test both read all 36 numbers in an ordinary font, from 30 to 400 pixels high, but only 22 of 36 made of 5 x 7 large dots. That is the model.

The draft model's guesses were compared with an independent implementation on the processor that read the same inner states: at 257 places the same first guess in 98.8%, the same seventh in 93.4%. (The one before,
at 3,451 places: 98.5 and 96.8%.) Rounding decides the rest.

## How fast

All numbers in this section were measured on the PC described at the beginning: a Ryzen 5 1600X, 64 GB of DDR4-2666 and two RX 7900 XTX, the second behind the chipset, with Debian 13 and ROCm 10.2.

Version 0.1.0 on 2026-12-29 with default settings (two chats of up to 204,800 tokens, draft model on):

BetterBench `--quick`, one chat, temperature 0.7, against Valinor with the same draft model (run of 2026-12-23, same corpus and settings):

| | Valinor | RedChonk |
| --- | --- | --- |
| Writing, weighted over six kinds of text | 136 tok/s | 193 tok/s |
| Code | 137 | 213 |
| Prose | 123 | 152 |
| Reading 1,534 tokens | 1,067 tok/s | 3,824 tok/s |
| Reading 47,576 tokens (BetterBench calls it 64,000) | 1,212 | 4,206 |

The engine's own `bench` (temperature 0, 400 tokens per answer, three rounds): one chat 144 to 157 tok/s, two at once 234 to 249 tok/s together. Two chats of 161,000 tokens each
wrote about 206 tok/s together, and no pause in either was longer than 25 ms. While one chat read 28,721 tokens in 9.6 s, the other got 476 pieces of its answer.

Pictures (measured on 2026-12-29 with version 0.2.0, default settings). The time is that for the whole prompt, with the question:

| Picture | Tokens of the prompt | Alone | While the other chat writes |
| --- | --- | --- | --- |
| 300 x 200 | 108 | 0.7 s | |
| 640 x 480 | 444 | 0.6 s | 1.3 s |
| 1400 x 1000 | 1,848 | 2.8 s | 5.4 s |
| 1540 x 1540 | 3,092 | 5.9 s | 12 s |

Meanwhile the other chat gets about half its usual text; its longest pause was 73 ms (74 ms while a text of 6,008 tokens was read). With 195,000 and 198,000 tokens in
the two chats, the second of them with a picture, it was 71 ms. Writing without pictures is as fast as before: 151 to 161 tok/s alone, 231 to 245 for two.

All of these were measured with the main card at its default limit of 303 W. Since the evening of 2026-12-29 it is limited to 272 W, because its hotspot reached 111 C (two runs each,
alternating):

| | 303 W | 272 W |
| --- | --- | --- |
| Two chats writing, together | 262 and 264 tok/s | 254 and 261 tok/s |
| Reading a text | 4,332 and 4,364 tok/s | 4,377 and 4,380 tok/s |
| A picture of 1540 x 1540 | 6.1 s | 6.2 s |
| Highest hotspot in these short runs | 111 C | 106 C |

After 60 s of steady reading the hotspot is at 110 C with 272 W, too.

Long conversations (2026-12-30, 0.3.0, `--ctx 409600`, 272 W, both chats filled with source code to the same length, temperature 0, one run; with `--ctx 204800` a pass took the same
time within 4% up to 195,000 tokens). A chat takes memory only as it grows, so the limit itself costs nothing:

| Tokens in each chat | One writes | Both write, together | Reads new text | Reads beside a writer | Longest pause of that writer |
| --- | --- | --- | --- | --- | --- |
| 10,000 | 143 to 161 tok/s | 259 tok/s | 5,000 tok/s | 2,019 tok/s | 61 ms |
| 100,000 | 172 to 179 | 252 | 4,850 to 4,970 | 2,001 | 76 ms |
| 200,000 | 143 to 154 | 235 | 4,170 to 4,330 | 1,679 | 84 ms |
| 300,000 | 142 to 163 | 236 | 3,350 to 3,570 | 1,438 | 120 ms |
| 395,000 | 127 to 134 | 207 | 2,550 to 2,810 | 1,153 | 130 ms |

A conversation of 328,652 tokens came back from RAM in 0.8 and 2.1 s; reading it had taken 81 s. The other chat's longest pause meanwhile was 67 ms.

The search described under "Searching a long context" came with 0.3.2. Both versions one after the other as in the table above (2026-12-30, 272 W, one run each; the first number is chat 0, the
second chat 1; "up to" is where the new text ended, about 85,000 to 108,000 tokens of it from 200,000 on):

| Reading new text, up to | 0.3.1 | 0.3.2 |
| --- | --- | --- |
| 100,000 | 4,998 and 4,872 tok/s | 5,088 and 4,977 tok/s |
| 200,000 | 4,363 and 4,203 | 4,769 and 4,634 |
| 300,000 | 3,610 and 3,420 | 4,366 and 4,027 |
| 395,000 | 2,921 and 2,656 | 3,813 and 3,326 |
| 395,000, beside a writer | 1,152 | 1,321 |
| Longest pause of that writer | 138 ms | 109 ms |

Both writing at 395,000 tokens: 217 and 213 tok/s, with 19.5 and 19.3 against 19.2 and 19.0 ms per pass. The search of a pass has not changed.

What makes long conversations slower is the search through all earlier tokens, not the memory that the contexts take from the experts. Two chats of 161,000 and 171,000 tokens, once with
3.8 GiB of the main card taken away (`--reserve 4.33`, 4,162 instead of 5,392 experts at the start; one run each):

| | all memory | 3.8 GiB less |
| --- | --- | --- |
| A pass, one chat writing | 13.9 and 13.3 ms | 14.3 and 13.9 ms |
| A pass, both writing | 16.4 and 16.2 ms | 16.4 and 15.8 ms |
| Reading | 4,743 and 4,585 tok/s | 4,523 and 4,425 tok/s |

From 200,000 to 395,000 tokens a pass grew from 13.9 and 13.1 to 14.7 and 14.6 ms for one chat, from 16.6 and 16.3 to 19.1 and 18.7 ms for two. So contexts in 8 bits instead of 16 would win back little by
their size, and cost precision: not done.

What version 0.3.0 brought, the changes of the night to 2026-12-30 (two lanes for prompts, one launch between two mixers, matrices in tiles, a smaller picture reader, threads that sleep). Both versions as a
server with default settings, 272 W, the same questions, two runs each, alternating:

| | 0.2.0 | 0.3.0 |
| --- | --- | --- |
| One chat writing | 161 and 161 tok/s | 178 and 174 tok/s |
| Two chats writing, together | 241 and 237 | 275 and 275 |
| Reading a text | 4,290 and 4,299 | 5,958 and 5,959 |
| Reading a text while the other chat writes | 12.0 and 12.0 s | 11.7 and 11.7 s |
| A picture of 1540 x 1540 | 6.1 and 6.1 s | 3.7 and 3.7 s |
| The same while the other chat writes | 12.7 and 12.7 s | 7.2 and 7.2 s |
| Longest pause of the other chat | 66 ms | 63 ms |
| Processor while writing | 74 to 78 W | 34 to 37 W |

A text read beside a writer gains little, because only one lane is used then, for the sake of the writer: a layer of the prompt and a pass take turns.

Where the time of a pass went in 0.2.0 (`REDCHONK_TIMES=1`): with two tokens 9.1 ms on the cards, 0.7 ms more for each further token, then 2.5 ms for the draft model. The processor queues it all in
0.6 ms. The main card is the limit: it is busy all the time, while the helper waits between its answers.

Another draft model came with 0.4.0. All that were published for this model were compared on the same 34 recorded answers (agents with tools, short questions, questions behind 42,800 tokens of files; the
server's default temperature of 0.7), calculated on the processor at 6,197 places:

| Draft model | Parameters | First guess right |
| --- | --- | --- |
| TensorFold's, in 4 bits (up to 0.3.2) | 922 million | 52.3% |
| the same in full precision | | 52.2% |
| andginja's v12 | 560 million | 60.3% |
| tlwu's | 560 million | 60.8% |
| Red Hat's | 489 million | 66.8% |
| at 1,948 of these places: Red Hat's in full precision, in 4 bits | | 69.3%, 68.7% |

Then in the server (2026-12-31, version 0.3.2 with either draft model, 272 W, temperature 0.7, 36 answers of up to 700 tokens; two runs with the old one):

| | the old one | Red Hat's |
| --- | --- | --- |
| Short questions | 171 and 176 tok/s | 233 tok/s |
| Questions behind 50,000 tokens of files | 143 and 145 | 210 |
| Two chats, together | 248 and 251 | 325 |
| Tokens per pass (short, long, two chats) | 1.99, 1.77, 1.87 | 2.63, 2.56, 2.43 |

Version 0.4.0 as a whole, with the two changes below: 239, 212 and 333 tok/s, with 11.0, 11.9 and 12.7 ms per pass (one run).

Two ideas from Pyroclast 0.7 came with it. In `lab`, one after the other on the same text, the same bits every time; before each arrow the unchanged kernels, at the beginning and at the end:

| | |
| --- | --- |
| Reading 8,192 tokens, the next columns loaded while multiplying | 4,831 and 4,795 -> 5,130 tok/s |
| The same behind 100,000 tokens | 3,899 and 3,864 -> 3,994 |
| A pass of one token, weights past the cache | 8.24 and 8.34 -> 8.04 ms |
| A pass of four tokens | 10.01 and 10.05 -> 9.87 ms |

Version 0.7.0 (2026-12-31, 272 W), in `lab`, the same bits before and after. The first two changes are Pyroclast's (0.7.5):

| | before | after |
| --- | --- | --- |
| Reading 8,192 tokens: rows of the experts' second matrix in four orders, a prompt's values read once for all heads | 5,403 to 5,469 tok/s | 5,620 to 5,638 |
| The same behind 250,000 tokens | 3,736 to 3,764 | 3,836 and 3,838 |
| A pass of 3 tokens behind 250,000: fewer earlier tokens per group (attention 8 and search 64; 32 and 32) | 10.96 and 11.01 ms | 10.83; 10.85 |
| A pass of 5 tokens there | 12.86 and 12.90 | 12.72; 12.73 |

Between two passes lie about 1.2 ms (timeline of 19 passes, which adds some 5 us to each of the 57 launches): 0.14 for the draft model's memory, 1.07 for its guesses, of which 0.30 are the search through its list
of words, and 0.03 until the next pass begins on the card.

What drawing the guesses brings, at the same places of the same texts (12 answers of 700 tokens with drawn guesses, temperature 0.7; 6,739 places, chances reported by the card): the likeliest
token counts in 62.0% of cases, a drawn one in 65.3%, the kind the engine chose in 65.2%. Where the draft model gives its first token less than half, it is 19% against 30%; above 99% both have 87%.

By the clock (16 answers of 700 tokens each way, 6 of them behind 200,000 characters of files): 238.0 instead of 232.9 tok/s, 2.78 instead of 2.60 tokens per pass, 11.70 instead of 11.17 ms per pass. Other texts
come out each time, and that moves the speed as much as the rule does: in these 12 answers it was 2.11 tokens per pass, in 12 others to the same questions without drawn guesses 2.12. The 5% calculated before were too much: that
calculation knew nothing of the step in time at 5 tokens per pass and looked ahead at guesses it must not look at.

Version 0.7.1 (2027-01-01, 272 W) takes four things from a review of the code. In `lab`, the kernels swapped within one start, the same bits throughout, behind 30,000 tokens:

| | before | after |
| --- | --- | --- |
| Experts' second layer while writing: 16 columns at a time instead of 32, their numbers in 16 bits. A pass of 1 token | 8.46 and 8.47 ms | 8.46 ms |
| The same, 3 tokens | 9.79 and 9.79 | 9.72 |
| The same, 5 tokens | 11.16 and 11.21 | 11.11 |
| Draft model's word list read past the cache (`f_head`) | 0.297 ms | 0.288 and 0.289 |
| Its best words: only the lane that had the highest looks for its next one (`f_top`) | 0.037 | 0.032 to 0.034 |
| VRAM: smaller blocks for small things, one memory for the mixers' convolution and the attention's queries | 5,516 experts on the main card | 5,534 |

The finished version against 0.7.0 in the same way, both kernels twice: 1 token 8.47 and 8.47 -> 8.46 and 8.47 ms, 3 tokens 9.73 and 9.74 -> 9.67 and 9.68, 5 tokens 11.07 and 11.09 -> 11.03 and 11.01.

The registers of `p_dot_tiles` no longer spill (76 before); reading is as fast as it was. From the same review, measured and left out: the experts' matrices for prompts with half of the columns decoded at a time
(1,579 to 1,586 ms instead of 1,569 to 1,582 for 8,192 tokens), a pass's attention with the prompts' way of adding up values (the same time), and an expert's checksum taken while it is copied (0.224 ms both ways: after the checksum
it is in the processor's cache anyway). That last one was not the whole truth: past the cache and into the buffer that the card reads, it brought a lot in 0.13.0 (see "Reading").

Version 0.8.0 (2027-01-01, 272 W). Old and new launches side by side in one start of `lab`, experts fixed, temperature 0.7, the middle of 150 passes in ms; where there are two numbers it was measured twice.
Every pass drew the same words with the same highest scores:

| | 0.7.1 | with 28 of 64 parts on the helper |
| --- | --- | --- |
| New chat, 1 token | 7.93, 7.93 | 7.46, 7.47 |
| 3 tokens | 9.24, 9.32 | 8.83, 8.86 |
| 5 tokens | 10.52, 10.60 | 10.18, 10.18 |
| Behind 250,000 tokens, 1 token | 9.35 | 8.89 |
| 3 tokens | 10.75, 10.83 | 10.37 |
| 5 tokens | 12.54 | 11.77 |

With 22, 24, 26, 28 and 30 parts on the helper a pass of 3 tokens behind 250,000 took 10.39, 10.38, 10.35, 10.37 and 10.28 ms: 30 is the setting, and the most that fits into the memory set aside for it. The
search alone, without the helper's share, behind 250,000 tokens at temperature 0: 1 token 9.31 -> 9.05, 3 tokens 10.69 -> 10.52, with keys that get no place in the 96 MB cache (9.19 and 10.61 with a place).
In a new chat the shorter list of words to draw from brought nothing by itself (9.24 and 9.32 -> 9.24). Not measured: the final settings all together against 0.7.1, and whether passing the cache costs
something in chats short enough for their keys to stay in it.

Version 0.8.1 (2027-01-01, 272 W). Measured in the same way, 0.8.0 three times and 0.8.1 twice in turn, the average of those middles in ms. Every pass drew the same words:

| | 0.8.0 | 0.8.1 | |
| --- | --- | --- | --- |
| New chat, 1 token | 7.34 | 7.25 | -1.2% |
| 3 tokens | 8.65 | 8.57 | -0.8% |
| 5 tokens | 10.23 | 10.14 | -0.9% |
| Behind 100,000 tokens, 1 token | 8.25 | 7.96 | -3.6% |
| 3 tokens | 9.58 | 9.25 | -3.4% |
| 5 tokens | 11.09 | 10.69 | -3.6% |
| Behind 250,000 tokens, 1 token | 8.68 | 8.35 | -3.8% |
| 3 tokens | 10.13 | 9.73 | -3.9% |
| 5 tokens | 11.73 | 11.32 | -3.5% |

Two things did it. Kernels of more than 8 KB read their own code as data when they begin (`code_ahead` in `prelude.h`): without it the same build takes 10.22 instead of 10.14 ms in a new chat with 5 tokens and
9.93 instead of 9.73 behind 250,000 with 3. And `best_row` loads whole lines, counts without branches and notes what it found instead of reading the values again: 33 instead of 68 us in each of the 8 layers
(behind 250,000 tokens, 3 tokens, with the timeline's share). In new chats, where it only serves the words, it brought nothing.

Version 0.9.0 (2027-01-01, 272 W) was made for the release: old formats and other cards' code are gone, much was written anew, and the kernels are the same instructions as in 0.8.1. In one start, its own kernels and
0.8.1's drew the same words in passes of 1, 3 and 5 tokens, in 7.45 and 7.43, 8.69 and 8.68, 10.09 and 10.10 ms (before and after, in the middle of 150) against 7.41, 8.71 and 10.10 ms. After 16,000 tokens read beside a
writing chat, state and scores are those of 0.8.1, bit for bit. `tools/speed.py` with default settings, one run:

| | each chat | all together, by the clock |
| --- | --- | --- |
| One chat, 12 short questions | 251.8 tok/s | 243.0 tok/s |
| One chat, 6 questions behind 42,768 tokens of files | 245.4 | 66.8 |
| Two chats, 12 short questions | 206.3 | 349.8 |
| Two chats, 6 questions behind the files | 198.4 | 319.0 |

Reading: 42,768 tokens at 5,932 tok/s, 6,543 at 4,398, 26,022 at 5,403, and the same number while the other chat wrote at 2,376, whose longest pause was 58 ms. The 66.8 by the clock are no mistake: another question behind
the same files is another conversation from the first different word on, and there is no state to go back to at that place, so the files were read again each time (7.2 to 7.7 s). In the next row the same questions came again,
and nothing had to be read. Older versions do the same, and 0.10 and 0.11, too.

Version 0.12.0 (2027-01-02, 272 W) keeps a state near the end of every long prompt (see "Memory of the main card"). `tools/speed.py` with default settings, one run, the same questions and the same 42,768 tokens of files:

| | each chat | all together, by the clock |
| --- | --- | --- |
| One chat, 12 short questions | 249.6 tok/s | 241.2 tok/s |
| One chat, 6 questions behind the files | 245.0 | 196.2 |
| Two chats, 12 short questions | 204.8 | 356.3 |
| Two chats, 6 questions behind the files | 190.7 | 315.0 |

Each of the six questions behind the files read 1,815 to 1,823 tokens, in 0.43 s the first and 0.72 s the others, where the chat before had to go to RAM first. The files alone had taken 7.30 s. So 66.8 by the clock became
196.2. The rest is as before: 42,768 tokens at 5,861 tok/s, 6,543 at 4,736, 26,021 at 5,615, and 26,022 while the other chat wrote at 2,367, whose longest pause was 72 ms. A picture of 1540 x 1540 (3,089 tokens) with its
question took 3.8 to 4.0 s until the first word (three pictures). `check` reads another question behind 20,000 tokens from such a state, 1,804 tokens of 20,236, and gets the same bits as from the beginning.

Version 0.13.0 (2027-01-02, 272 W) changes little with two cards. The same test, one run: short questions 253.7 tok/s for one chat, two together 351.2 by the clock; behind the files 235.2 and 313.9; 42,768 tokens read at 5,810 tok/s, 6,543
at 4,739, 26,021 at 5,582, and 26,022 while the other chat wrote at 2,394, whose longest pause was 70 ms.

The dashboard (0.10.0) costs nothing that could be measured. Short questions at temperature 0, 2027-01-01, 272 W, four rounds in changing order, the middle of each:

| | one chat | two chats, by the clock |
| --- | --- | --- |
| Nobody looks | 307.5 tok/s | 391.8 tok/s |
| Another program asks for its numbers every two seconds | 309.4 | 400.3 |
| The page is open in a browser on the same PC | 310.6 | 394.4 |

These four questions are easier to guess than those of `tools/speed.py`: compare them only with each other. The cards' sensors take about 11 ms to read, so they are read only when the page asks, and at most once a second.

Not worth it (tried on this PC):

- A larger share of the words' scores for the helper card, though it is through with its rows first: 32, 34 and 36 of 64 parts were never quicker than 30 (behind 250,000 tokens, 3 tokens: 10.39 ms with 30,
  then 10.41, 10.45 and 10.50).
- `best_row` as one small loop, 6.6 instead of 37 KB, in the belief that it waits for its code: 117 instead of 68 us. It had more instructions for each value, and that is what counts there.
- Fetching 3 lines of code ahead instead of 2 (`s_set_inst_prefetch_distance`): no difference beside `code_ahead`, and alone none either.

- sh0wie's draft model, TensorFold's trained further on code and agents: 175, 144 and 249 tok/s in the test above, as before.
- Also from Pyroclast 0.7: the experts' second matrix unpacked in halves (reading 1 to 2% faster alone, nothing on top of the change above), the experts with the next columns on their way (1%), and all
  shares of the drawing at once (nothing).

- At temperature 1 without any limit guesses are right so rarely that they bring nothing (122 tok/s with and without).
- Dice that the draft model knows (2026-12-31). The engine drew by one random number per token (Gumbel), and the draft model added the same numbers to its own scores. In a simulation the first
  guess was right in 60 to 80% of cases instead of 49%; in truth nothing changed. 36 answers of up to 700 tokens at temperature 0.7, before and after: 176 and 171 tok/s for short questions, 145 and 143
  behind 50,000 tokens of files, 251 and 248 for two chats together. A recording of 13,154 places says why: the draft model is mostly wrong about the text, not about the draw. The likeliest token
  was right in 51.2% of cases, the best mix with the dice in 52.2%.
- A better choice of the number of guesses, worked out from the same recording with 9.4 ms for a pass of one token, 0.7 ms for each more and 2 ms between passes: the engine's way 148 tok/s, always
  three guesses 139, a learned mix of several signals 149, knowing beforehand how many are right 165. Valinor, with the same draft model, had 40% of its guesses right in daily use, this engine 41%.
- A second queue, or waves within `d_between`, that fetch the next weights into the card's 96 MB cache: the memory is busy already.
- Fetching two or three cache lines ahead instead of one: the same time.
- Looked into on 2026-12-31 for 0.7.0: **the picture reader's weights on the card for good** would gain next to nothing, because they arrive in time: of the 23 ms per layer for a picture of 1,072 tokens the card
  waits less than one after the first. **A shorter list of words for the draft model**: with the first 32,768 and those of the last 100,000 tokens instead of the first 65,536 and all, a third less to read, about
  0.16 ms per pass (calculated), but 0.9 to 1.0% more of the tokens in three texts could not be guessed. **The rows of the experts' second matrix in eight orders instead of four**: no faster, and three registers spill.
- Choosing the experts before the next projection begins: they are chosen 45 us earlier, but the launch takes 20 us longer, and a pass is not faster.
- The arguments of the kernels in VRAM instead of RAM: no difference.

### With one card

Version 0.13.0 on this PC with one card (`lab --helper none`, 2027-01-02, 272 W, 16 lanes of PCIe 3.0, no desktop, 5,534 experts on the card and 8,802 only in RAM). Each row: two passages of 37,000 tokens, in the order they were measured.
"Bringing an expert" is what the engine itself measures at the start, with the way over to the card.

| Reading 37,000 tokens | tok/s | experts brought | bringing an expert |
| --- | --- | --- | --- |
| As in 0.12.0 | 1,201 and 1,382 | 35,498 and 32,070 | 681 us |
| The new way of copying | 1,743 and 1,831 | 47,060 and 44,109 | 339 us |
| Chunks of 8,192 in two lanes as well | 3,103 and 3,319 | 25,040 and 22,911 | |
| **Chunks of 16,384 in one lane** | **3,439 and 3,606** | 17,302 and 15,945 | |
| Chunks of 16,384 in two lanes | 3,310 and 3,466 | 18,332 and 16,947 | |
| Chunks of 4,096 in two lanes | 2,543 and 2,691 | 33,916 and 31,583 | |
| Chunks of 2,048 again | 1,823 and 1,907 | 44,174 and 41,941 | |

With the old way more experts stayed with the processor, which is why fewer were brought. The rows have 8 parts of the staging area. The finished version has 16: measured later in the same start, when no expert could come back to the card any more
(`fixed`), it read 2,710 and 2,871 instead of 2,509 and 2,677. Groups of 128 tokens per expert (`p_expert1_wide`) instead of 64 gained nothing (3,103 and 3,319 against 3,115 and 3,341 with chunks of 8,192).

State and scores after 21,000 tokens had the same bits with chunks of 2,048, 8,192 and 16,384, and `check` at 20,000 passed with one card.

What it costs: whoever asks while a long chunk is on its way waits for its end. A short question 1, 2.5 and 4 s after a prompt of 51,000 to 58,000 tokens had begun got its first word after 3.7, 4.1 and 7.2 s, and then wrote with pauses
of up to 217 ms while the other one was read (still under `fixed`, which makes reading slower). The same was not measured with 0.12.0.

On another PC, with older versions:

Measured on 2027-01-01 with version 0.9.0 on a second PC: Ryzen 7 5800X (8 cores), 64 GB of DDR4-3000 (62.7 GiB usable), one RX 7900 XTX (PCIe 4.0 x16, default 339 W power limit, driving a three-display KDE Plasma Wayland desktop), NVMe SSD, Ubuntu 26.04.1 LTS (kernel 7.0.0) and ROCm 10.2.

The first start failed, and 0.10.1 has the repair. HIP had named too much free memory: it does not count what graphics programs hold (23.91 GiB free by HIP, 22.92 by Linux, with the desktop holding 1.06). So the engine took about 23.4 GiB,
together with the 1.48 GiB of the desktop more than the card has. Such an allocation does not fail: the driver moves somebody's memory out to RAM when it is needed. The RAM was full of experts, so it went on to the swap file (up to
17 GiB); the desktop held a lock meanwhile that the driver needed to let the engine go on, for more than 245 s. The engine read 2,048 tokens, gave up on the next prompt, and crashed on its way out, because `exit` took HIP apart while another
thread was still using it.

Since 0.10.1 the smaller number of HIP's and Linux's holds, and a card of which others hold more than 320 MiB at the start gets half a GiB more room, because the desktop's share went from 1.0 to 1.5 GiB and back within one evening.
After an error the program ends without taking HIP apart.

All measurements and tests below are of 0.9.0 with `--reserve 1.5`, which left about 0.4 GiB really free (otherwise the defaults, with draft model and picture reader). That puts 5,199 to 5,217 of the 14,336 experts on the card and 9,119 to 9,137 only in RAM. With that setting, every test passed: `cargo test --release` (90 passed, 0 failed), `check` (`all is well`), `check --at 150000 --n 8` (`all is well`, 1.58 GB SSD round-trip bit-identical, max KL 2.7e-4), `check --picture --at 3300` (`all is well`, 1540 x 1540 picture), `same` (all 6 cases 200/200 identical) and `tools/server_test.py` (`ALL CHECKS PASSED`).

Server startup and footprint (`--reserve 1.5`, with picture reader): 51.0 s on the first start and 53.2 s on the second (with `redchonk.eprof`); process RSS 49.3 GiB (~7.4 GiB system RAM left available) and 22.4 GiB VRAM (23.6 of 24.0 GiB on the card with the desktop). Highest temperatures seen across all runs: GPU hotspot 92 C (77 to 91 C in benchmarks), NVMe 80 C.

`tools/speed.py` (temperature 0.7, answers of up to 700 tokens, fixed seeds, Python 3.14.4 standard library; two runs on the first server start before `redchonk.eprof` existed, then two runs after restarting with the learned profile). The last two values of the second run are missing, because the script that watched the PC broke it off:

| `tools/speed.py` (`--reserve 1.5`) | First start (run 1 / run 2) | Second start, learned profile (run 1 / run 2) |
| --- | --- | --- |
| The files read for the first time (43,057 tokens) | 1,296 / 1,719 tok/s | 1,739 / 1,742 tok/s |
| One chat, short questions (each / by the clock) | 141.9 / 133.7 and 142.5 / 133.7 tok/s | 135.5 / 127.3 and 136.2 / 127.9 tok/s |
| One chat, behind 43k tokens of files (each / by the clock) | 152.4 / 21.2 and 156.7 / 37.7 tok/s | 150.2 / 22.0 and 143.8 / 30.6 tok/s |
| Two chats, short questions (each / together by the clock) | 86.1 / 150.6 and 84.2 / 140.9 tok/s | 84.2 / 146.1 and 83.2 / 147.5 tok/s |
| Two chats, behind 43k tokens of files (each / together by the clock) | 108.4 / 190.4 and 106.3 / 185.0 tok/s | 107.2 / 184.9 and 102.8 / 184.0 tok/s |
| Reading alone, 6,369–6,370 tokens | 1,427 / 1,476 tok/s | 1,449 / 1,443 tok/s |
| Reading alone, 25,977 tokens | 1,733 / — tok/s | 1,764 / 1,753 tok/s |
| Reading 25,977 tokens while another chat writes | 1,136 / — tok/s (618 pieces, max pause 113 ms) | 1,129 / 1,137 tok/s (616–617 pieces, max pause 115 / 107 ms) |

"One chat, behind the files" is so much slower by the clock because the files are read again for each new question (see 0.9.0 above): a state to go back to was only kept where more than 1,024 tokens follow, and the questions have about 15. Since 0.12.0 there is one near the end of the files, too; with one card that has not been measured.

A 1540 x 1540 picture with `"What is this?"`, alone on the learned server (3,099 prompt tokens, uncached, two runs): **5.08 s** and **5.00 s** for the prompt (6.30 s and 5.99 s total including the 125- and 143-token answers).

`bench` (temperature 0, 300 tokens per answer, 2 rounds, `--reserve 1.5`), first before any `redchonk.eprof` existed, then with the learned profile across 4, 6 and 8 threads (the default is all 8 cores):

| `bench` (`--reserve 1.5`, round 1 / round 2) | First start, 8 threads | Learned, 4 threads | Learned, 6 threads | Learned, 8 threads (default) |
| --- | --- | --- | --- | --- |
| `REDCHONK_COSTS` (H2D expert / CPU 1 tok / CPU 32 tok) | — | 496 / 117 / 1,601 us | 506 / 102 / 1,384 us | 501 / 88 / 1,002 us |
| Read 2,048 tokens | 1,177 / 1,346 tok/s | 1,107 / 1,220 tok/s | 1,095 / 1,240 tok/s | 1,177 / 1,304 tok/s |
| Read 8,192 tokens | 1,347 / 1,573 tok/s | 1,255 / 1,449 tok/s | 1,260 / 1,461 tok/s | 1,348 / 1,570 tok/s |
| Read 32,768 tokens | 1,521 / 1,900 tok/s | 1,424 / 1,722 tok/s | 1,441 / 1,732 tok/s | 1,534 / 1,875 tok/s |
| Write alone | 116.7 / 148.5 tok/s | 64.4 / 118.3 tok/s | 89.5 / 134.5 tok/s | 91.1 / 138.4 tok/s |
| Write two chats, together | 138.1 / 157.1 tok/s | 116.5 / 133.5 tok/s | 140.5 / 156.6 tok/s | 148.0 / 162.1 tok/s |

All 8 cores (`--threads 8`, the default) is clearly best: cutting to 6 or 4 threads slows both reading and writing, because with one card the processor calculates 12 to 32% of the experts while writing.

The dashboard of 0.10.0 was looked at there, too: loading, overview, chat and all sensors were right, with nothing of a second card.

Version 0.10.1 ran there as it comes, without `--reserve`, with a browser, Steam and chat programs open. They held 1.9 GiB of the card; the engine left 1.0 GiB free beside that, took 20.9 GiB, and had 4,729 experts on the card. While
`tools/server_test.py` and `tools/speed.py` ran, the free part went down to 339 MiB once: with half a GiB less room the graphics memory would have run out again. In 31 minutes the kernel named no blocked task and moved nothing out of the card,
and `check` ended with "all is well" (4,796 experts). Hotspot at most 90 C, NVMe SSD 79 C.

| `tools/speed.py`, 0.10.1, two runs | each chat | all together, by the clock |
| --- | --- | --- |
| One chat, 12 short questions | 122.8 and 121.0 tok/s | 115.4 and 113.3 tok/s |
| One chat, 6 questions behind 43,057 tokens of files | 127.6 and 131.5 | 17.5 and 21.1 |
| Two chats, 12 short questions | 74.1 and 74.5 | 130.4 and 132.1 |
| Two chats, 6 questions behind the files | 71.9 and 67.3 | 33.2 and 32.7 |

Reading: 43,057 tokens at 1,170 and 1,250 tok/s, 6,370 at 1,187 and 1,198, 25,977 at 1,415 and 1,426, and the same number beside a writing chat at 912 and 962 (longest pause 228 and 144 ms). Only 5.5 GB of RAM were free beside the
engine, so it kept fewer conversations than `--park` allows, and three of six had to be read again in the last row.
