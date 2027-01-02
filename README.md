# RedChonk

An inference engine for one model on one kind of graphics card: **NemoChonk Nano 95B A7B on one or two Radeon RX 7900 XTX**, under Linux.

The model has 45 GiB of experts, more than such a card holds. RedChonk spreads them over the graphics memory and the RAM so that it still answers fast, and it serves **two long conversations at the same
time**: up to 409,600 tokens each, and while one reads a long text the other goes on writing. It reads text and pictures, writes text, and offers an OpenAI-compatible server.

Free for noncommercial use, see [Licence](#licence).

This project was made with the help of AI.

## Who it is for

It was written for one person's PC, where coding agents work on two things at once: a Ryzen 5 1600X from 2017, 64 GB of RAM and two RX 7900 XTX, the second one behind a slow link. Neither
conversation should have to wait for the other, and both should be able to hold whole projects.

So it does one thing. It is for you if you have such a card and want this model. It is not for you if you want other models, other cards, Windows or a program for everybody: llama.cpp does all of that.

## How fast

On the PC above, with the main card limited to 272 W, Debian 13 and ROCm 10.2. Every row names the version it was measured with; [docs/DESIGN.md](docs/DESIGN.md#how-fast) has all numbers with their settings,
and what was tried and did not help.

| Two RX 7900 XTX | | Version |
| --- | --- | --- |
| One chat writes, short questions | 250 tokens/s | 0.12.0 |
| One chat writes, behind 42,800 tokens of files | 245 tokens/s | 0.12.0 |
| Two chats write, together, short questions | 356 tokens/s | 0.12.0 |
| Two chats write, together, behind the files | 315 tokens/s | 0.12.0 |
| Two chats of 395,000 tokens each write, together | 213 tokens/s | 0.3.2, older draft model |
| Reading 42,768 tokens of files | 5,861 tokens/s: 7.3 s | 0.12.0 |
| Another question behind the same files | 0.4 to 0.7 s until it is read | 0.12.0 |
| Reading 26,021 tokens, alone | 5,615 tokens/s | 0.12.0 |
| The same while the other chat writes | 2,367 tokens/s; the other chat's longest pause was 72 ms | 0.12.0 |
| Reading on behind 300,000 tokens, up to 395,000 | 3,326 and 3,813 tokens/s | 0.3.2 |
| Longest pause of a chat while the other one reads, both near 395,000 tokens | 109 ms | 0.3.2 |
| A picture of 1540 x 1540, with its question | 3.8 to 4.0 s | 0.12.0 |

The rows of 0.12.0 come from one run of `tools/speed.py`, apart from the picture: answers of up to 700 tokens at temperature 0.7. The 213 tokens/s were measured at temperature 0.

**With one card**, on another PC: a Ryzen 7 5800X, 64 GB of DDR4-3000 and one RX 7900 XTX at its usual 339 W, which also draws the desktop on three screens; Ubuntu 26.04 and ROCm 10.2. Two runs of `tools/speed.py` each, after the
server had learned which experts are busy. What else is open takes graphics memory and RAM away from the engine, and that shows:

| One RX 7900 XTX | Few programs open | Browser, Steam and chat programs open |
| --- | --- | --- |
| One chat writes, short questions | 136 tokens/s | 121 to 123 tokens/s |
| One chat writes, behind 43,000 tokens of files | 144 to 150 tokens/s | 128 to 132 tokens/s |
| Two chats write, together, short questions | 146 to 148 tokens/s | 130 to 132 tokens/s |
| Two chats write, together, behind the files | 184 to 185 tokens/s | 33 tokens/s: RAM was short, and half of the files had to be read again |
| Reading 43,057 tokens | 1,739 and 1,742 tokens/s | 1,170 and 1,250 tokens/s |
| Reading 25,977 tokens, alone | 1,753 and 1,764 tokens/s | 1,415 and 1,426 tokens/s |
| The same while the other chat writes | 1,129 and 1,137 tokens/s | 912 and 962 tokens/s |
| Longest pause of the other chat meanwhile | 107 and 115 ms | 144 and 228 ms |
| A picture of 1540 x 1540, with its question | 5.0 to 5.1 s | not measured |
| Experts on the card, of 14,336 | 5,199 to 5,217 | 4,729 |
| Version and settings | 0.9.0, `--reserve 1.5` | 0.10.1, as it comes |

It started in 51 to 53 s and took 49.3 GiB of RAM, with the picture reader.

Since 0.13.0 one card reads long prompts much faster. That was measured only on the PC of the first table so far, using one of its two cards: 37,000 tokens at 3,439 and 3,606 tokens/s, and at 1,201 and 1,382 in the way of 0.12.0
([the details](docs/DESIGN.md#with-one-card)). Who asks something while the other conversation reads such a prompt may have to wait a few seconds for the first word.

No speed comes from lower precision or left-out experts. The scores agree with those of Pyroclast, where the maths comes from ([Is it right?](docs/DESIGN.md#is-it-right)).

## What you need

- **Graphics:** one or two Radeon RX 7900 XTX with 24 GB (chip `gfx1100`). With two, the better connected one becomes the main card by itself. An RX 7900 XT has the same
  chip but less memory and was never tried; no other card works.
- **RAM:** 64 GB. With two cards the experts take about 22 GiB of it. With one card the whole program took 49 GiB: then close other large programs.
- **Processor:** x86-64 with AVX2, FMA and F16C. An old one is enough with two cards; with one it calculates 12 to 32% of the experts, and its cores count.
- **Drive:** about 75 GB free, best on an SSD: the whole model is read at every start.
- **Linux** with the `amdgpu` driver of its kernel and `curl tar python3 python3-numpy python3-pil`; to build it yourself also [Rust](https://rustup.rs) and `gcc`. ROCm need not be installed: the setup fetches its own copy into the folder.

## Start

There are two ways to get it:

- **The finished program:** `redchonk-VERSION-linux-x86_64.tar.gz` from the [releases](../../releases). It needs glibc 2.39 or newer, as in Debian 13 or Ubuntu 24.04.
- **The source code:** this repository. `setup.sh` then builds the program, which takes a minute or two.

Unpack it, then in its folder:

    ./setup.sh          # checks the PC, loads ROCm and the model (about 60 GB), builds the program if it is not there
    ./start.sh          # the server, on http://127.0.0.1:8082/v1

Then open **http://127.0.0.1:8082/** in a browser: the [dashboard](#dashboard) shows what the engine does, also while the model loads, and has a small chat to try it.

`setup.sh` says what is missing and how to get it. If a download breaks off, run it again: it goes on where it was. On the PC above the server takes 40 to 65 s to start.

Try it in the terminal instead (not while the server runs):

    ./start.sh chat "Why is the sky blue?"

Or ask the server. Every program that lets you set an OpenAI base URL can use it; a key is not needed.

    curl http://127.0.0.1:8082/v1/chat/completions -H "Content-Type: application/json" \
      -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'

Do this once on a new PC, with the server stopped:

    ./start.sh check    # does the engine calculate right here? Ends with "all is well"
    ./start.sh bench    # how fast it is here

**The files.** They are not part of this repository; `setup.sh` loads them from Hugging Face and compares the checksums of the large ones. By hand they go into `models/`:

| | From | Size |
| --- | --- | --- |
| The model, MXFP4 | [ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 53.4 GB |
| The picture reader, `mmproj-BF16.gguf` (optional) | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 3.4 GB |
| The draft model, which makes writing faster (optional) | [RedHatAI/…-speculator.dflash2](https://huggingface.co/RedHatAI/NemoChonk-Nano-95B-A7B-Preview-speculator.dflash2), converted by `tools/draft_model.py` | 1 GB, then 0.35 GB |

If you have ROCm or the model already: `REDCHONK_ROCM=/opt/rocm REDCHONK_MODEL=/path/to/model.gguf ./start.sh`. Measured was ROCm 10.2.

## Recommended settings

The defaults are those of the PC above, and a good start everywhere.

- **Leave `--ctx 409600 --slots 2` as it is.** A conversation takes graphics memory only as it grows, so the high limit costs nothing.
- **Keep the draft model.** It only makes suggestions: every word is still drawn from the big model's own chances.
- **Keep old conversations with `--disk FOLDER`** if you go back to long ones after a restart: 145,000 tokens were back in 2.2 s instead of being read again in 27 s. It is off by default, because the
  conversations lie in that folder **unencrypted**. It writes 100 to 200 MB per turn of a long chat.
- **Watch the heat.** Reading loads the card fully; the hotspot of the main card reached 111 C at the usual 303 W. Limiting it to 272 W made that 106 C in short runs (109 C when 500,000 new tokens were read at a stretch) and cost little: 254 and 261 instead of 262 and 264 tokens/s for
  two chats. After a minute of steady reading it still got to 110 C, so let air in.
  Loading the model several times in a row also heats an NVMe drive.
- **A desktop on the same card:** the engine sees what the desktop holds and leaves 1 GiB free beside it. Whoever opens programs that need more of the card, such as games, gives more at the start: `--reserve 2`. If the graphics memory runs out, the desktop
  and the engine stand still for minutes.
- **One card:** close what you do not need; with a browser, Steam and chat programs open, most things were 10 to 30% slower. If RAM is still short: `--park 2`, and `./setup.sh --no-pictures`.
- **Three conversations:** `--slots 3 --ctx 270336`. That is hardly faster in all (340 instead of 329 tokens/s with 0.6.0), but nobody waits.

To start it with the PC, put your folder and user into `deploy/redchonk.service`; the commands are at its top.

## Commands

`./start.sh COMMAND` sets the paths to ROCm and the model and runs one of these:

    ./start.sh serve                      the server, on http://127.0.0.1:8082/v1
    ./start.sh chat "Why is the sky blue?"    one answer in the terminal; without a text a conversation, line by line
    ./start.sh bench                      speed of reading, of writing one answer, and of writing two at once
    ./start.sh chat "What is this?" --picture photo.jpg
    ./start.sh check                      do both ways through the model give the same answers?
    ./start.sh same                       does guessing ahead leave the text unchanged?
    ./start.sh logits --ids FILE --out FILE   the scores after every token, to compare with other engines
    ./start.sh see photo.jpg              what the picture reader alone makes of a picture, and how long it takes
    ./start.sh tokens "some text"         token ids; needs no card
    ./start.sh prompt request.json        the prompt made of a request; needs no card

`./start.sh --help` lists every option. Only one engine fits into the cards and the RAM: stop the server before `chat`, `bench`, `check` or `same`.

| Option | Default | |
| --- | --- | --- |
| `--model FILE` | `REDCHONK_MODEL` | the model file |
| `--draft FILE` | the one beside the model | the draft model, as `tools/draft_model.py` makes it; `none`: without |
| `--eyes FILE` | the one beside the model | the picture reader; `none`: text only |
| `--ctx N` | 409600 | longest conversation in tokens |
| `--slots N` | 2 | conversations at once, 1 to 3. Each can be as long as `--ctx` says; three were measured with `--ctx 270336`, together as much as two with the default |
| `--chunk N` | 2048 | tokens of a prompt that are read at once |
| `--reserve GIB` | 0.5; 1.0 if a desktop runs on the card | left free on the main card, beside what other programs hold already |
| `--reserve-helper GIB` | 0.3; 0.8 if a desktop runs on the card | the same on the helper |
| `--park GIB` | 8 | RAM for conversations that had to leave their slot; less if the PC has not that much free |
| `--disk FOLDER` | none | a folder on the SSD where conversations of 8,192 tokens and more outlive the server; `none`: nowhere. Only for `serve` and `chat` |
| `--disk-size GIB` | 60 | how much it may hold; the conversations that nobody has asked for the longest go first |
| `--main PCI`, `--helper PCI` | found by itself | which cards, such as `0000:0b:00.0`. The main one is the one with the fastest link; `--helper none`: one card alone |
| `--threads N` | the processor's cores | threads that calculate experts |
| `--profile FILE` | `redchonk.eprof` beside the model | which experts are busy, kept between starts; only `serve` and `chat` write it, not the tests |
| `--port N,N` | 8082 | one port or several |
| `--bind ADDR` | 127.0.0.1 | `0.0.0.0`: reachable from the network, without password or encryption |
| `--hosts NAME,NAME` | | names under which a proxy on this PC is reached |
| `--dashboard none` | on | without the [dashboard](#dashboard) |

## Dashboard

`http://127.0.0.1:8082/` is there whenever the server runs. `--dashboard none` switches it off.

![The overview page: speeds, chats, both graphics cards and the traffic between them and the RAM](docs/dashboard.png)

*Two cards, a minute after the start and after some short questions. Average reading is low here because almost all of those prompts had fewer than 20 tokens; long ones are read at thousands of tokens per second.*

- **Overview:** the speed of writing and reading, what the chats are doing, graphics memory, temperatures and power of the cards, traffic between RAM and cards, where the experts are, how many guesses came true, and the last 20 requests.
  The graphs go back 15 minutes.
- **Chat:** one conversation, with pictures, to try the model. It is kept in the browser's tab and forgotten when you close that. With `--disk`, the server keeps long conversations as it does those of other programs.
- The overview shows numbers only, never text from conversations, and has nothing that changes the server. It is part of the program: nothing is loaded from the internet, nothing of it is written to the drive.
- **From another PC:** only with `--bind 0.0.0.0`, at the address in numbers (`http://192.168.1.5:8082/`), or under a name that `--hosts` allows. There is no password: whoever reaches it can use the model.

## Server

- `POST /v1/chat/completions` and `POST /v1/responses`, streamed or whole: tool calls, thoughts (`reasoning_effort`, `reasoning_budget_tokens`), answers by a
  JSON schema (`response_format`), stop strings, penalties. Streamed, the arguments of a tool call arrive while the model writes them.
- **Thoughts:** the model needs to see its earlier thoughts, and programs should send them back with each answer (`reasoning_content`; the other usual names work, too). If a program leaves them out, the server puts them
  back into the answers it wrote itself. They then count as part of the prompt. `"preserve_thinking": false` in a request or `--thoughts as-sent` switches that off.
- Pictures (PNG, JPEG, WebP, GIF, BMP, TIFF) in messages of the user and in results of tools, as `data:` URLs. The server fetches no links. Whatever is longer than
  1,540 pixels is made smaller. `GET /health` says `"vision":true` if there is a picture reader.
- `GET /health`, `/v1/models`, `/props`, `/slots`, `/metrics` (llama.cpp's names), `/stats`, `/status`, and `/dashboard`, the numbers of the dashboard as JSON. Those change with the page: programs should read the others.
- `/metrics` also has numbers of its own, `redchonk:...`: bytes between RAM and each card, experts moved to the main card, who calculated the experts, and how many guesses
  came true by their position. They count from the start and also grow in the middle of an answer.
- Whoever hangs up ends the answer and frees the slot.
- 64 connections at once. If they are all taken, the one that has asked nothing for the longest time, and for more than 2 s, is closed for the next one; those being answered stay. A request has to arrive within 30 s, a long one within 30 s and
  a second more for every 100 KB.
- Only programs on this PC are served, and no web pages from elsewhere, unless `--bind` and `--hosts` say otherwise.

## Tests

    cargo test --release                        without a card and without a model
    cargo test --release -- --ignored           those that need the model file (REDCHONK_MODEL)
    ./start.sh check                            the engine against itself: the same bits however the tokens were read
    ./start.sh same                             guesses and a second chat must not change a text
    python3 tools/server_test.py [PORT]         checks a running server from outside
    python3 tools/speed.py [PORT]               how fast a running server is, with the same questions on every PC

The lines with `cargo` need the source code. `cargo` looks for ROCm in `REDCHONK_ROCM`, then in `rocm/` here or beside the repository, then in `/opt/rocm`.

`check` also saves a conversation and reads it back, in the folder for temporary files. If that is in RAM and RAM is scarce, as with one card: `mkdir -p target/tmp && TMPDIR=$PWD/target/tmp ./start.sh check`.

## When something does not work

- **"not enough RAM"** at the start: close other programs, see the recommendations above.
- **"the main card does not get on with the prompt"**, and the whole desktop hardly moves: something has taken the graphics memory that was left. Stop the engine, and start it with `--reserve 2` or more.
- **The start fails right after another engine ended:** the driver needs a few seconds to give the graphics memory back. Wait ten and start again.
- **"MEMORY ERROR: expert … has changed in RAM"** in the log, then "repaired from the model file": a bit in your RAM has changed. Every expert has a checksum, and the engine has loaded the damaged one again.
  If it comes back at the same physical address, that memory cell is broken: test your RAM. The PC above has such a cell.
- **Stop the server with Ctrl+C or SIGTERM, not with `kill -9`:** that can take the graphics driver with it.

## Where it comes from

- **[Pyroclast](https://github.com/AlienTekOrigin/Pyroclast)** by AlienTekOrigin is the beginning of it all. RedChonk started from its version 0.5.10: one model was kept, and the engine was changed for two cards and two
  conversations at once. The kernels' maths and much of the rest come from there, as do several later ideas. If you have another card or want other models, look there first.
- **[Red Hat's DFlash2](https://huggingface.co/RedHatAI/NemoChonk-Nano-95B-A7B-Preview-speculator.dflash2)** is the draft model. It guessed best of all that were published for this model when they were compared.
- **[Valinor](https://github.com/chaples55/valinor-llm)** ran on the same PC before and was the mark to beat.
- NemoChonk itself is by [Mistral](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), the GGUF files are by ggml-org and Unsloth.

None of them made or endorsed this program. How it works inside, and why: [docs/DESIGN.md](docs/DESIGN.md).

## Issues and pull requests

Both are welcome. This repository is a mirror of my own GitLab, so pull requests are not merged here: I take the changes over there, and they arrive with the next sync.

## Licence

RedChonk is under the [PolyForm Noncommercial License 1.0.0](LICENSE): you may use, change and share it for any noncommercial purpose. Commercial use is not allowed. That makes it source-available, not open source.

The parts that come from Pyroclast are under the [MIT licence](LICENSE-PYROCLAST-MIT), and stay so. The model, the draft model and ROCm have licences of their own; they are not part of this repository. The finished program also contains parts of Rust's library and of AMD's device library: [their licences](licences) are in its archive.
